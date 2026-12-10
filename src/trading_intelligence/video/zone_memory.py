"""Persistent, fail-closed memory for previously interpreted chart zones."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_LOCK = threading.RLock()
_MEMORY_VERSION = 3

# Normalized-image tolerances. These intentionally favor false misses over false hits.
_ENDPOINT_TOLERANCE = 0.012
_ANGLE_TOLERANCE_DEGREES = 2.5
_LENGTH_RELATIVE_TOLERANCE = 0.08


def _valid_segments(geometry: dict[str, Any]) -> list[dict[str, float]] | None:
    raw_segments = geometry.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments or len(raw_segments) > 250:
        return None
    segments = []
    for segment in raw_segments:
        if not isinstance(segment, dict):
            return None
        try:
            x1, y1 = float(segment["x1"]), float(segment["y1"])
            x2, y2 = float(segment["x2"]), float(segment["y2"])
            dx, dy = x2 - x1, y2 - y1
            length = math.hypot(dx, dy)
            angle = float(segment.get("angle_degrees", math.degrees(math.atan2(dy, dx))))
        except (KeyError, TypeError, ValueError):
            return None
        values = (x1, y1, x2, y2, length, angle)
        if not all(math.isfinite(value) for value in values):
            return None
        if length <= 0 or any(value < 0 or value > 1 for value in (x1, y1, x2, y2)):
            return None
        # Canonical endpoint order makes reversed Hough segments equivalent.
        endpoints = sorted(((x1, y1), (x2, y2)))
        segments.append(
            {
                "x1": endpoints[0][0],
                "y1": endpoints[0][1],
                "x2": endpoints[1][0],
                "y2": endpoints[1][1],
                "length": length,
                "angle": angle % 180.0,
            }
        )
    return segments


def _geometry_signature(geometry: dict[str, Any]) -> str | None:
    segments = _valid_segments(geometry)
    if segments is None:
        return None
    # Coarse bucket is only an index. A hit is always verified against stored geometry.
    features = [
        [
            round(item["x1"] / 0.04),
            round(item["y1"] / 0.04),
            round(item["x2"] / 0.04),
            round(item["y2"] / 0.04),
            round(item["angle"] / 5),
            round(item["length"] / 0.04),
        ]
        for item in segments
    ]
    features.sort()
    raw = json.dumps(features, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _read_registry(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"version": _MEMORY_VERSION, "entries": {}}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"version": _MEMORY_VERSION, "entries": {}}
    if not isinstance(value, dict) or not isinstance(value.get("entries"), dict):
        return {"version": _MEMORY_VERSION, "entries": {}}
    return value


def _identity(
    symbol: str, timeframe: str, signature: str, price_scale_signature: str
) -> str:
    normalized = "|".join(
        (
            symbol.strip().upper(),
            timeframe.strip().lower(),
            signature,
            price_scale_signature,
        )
    )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _segment_distance(left: dict[str, float], right: dict[str, float]) -> float | None:
    endpoint_error = max(
        math.hypot(left["x1"] - right["x1"], left["y1"] - right["y1"]),
        math.hypot(left["x2"] - right["x2"], left["y2"] - right["y2"]),
    )
    angle_delta = abs(left["angle"] - right["angle"])
    angle_delta = min(angle_delta, 180.0 - angle_delta)
    length_delta = abs(left["length"] - right["length"]) / max(
        left["length"], right["length"]
    )
    if (
        endpoint_error > _ENDPOINT_TOLERANCE
        or angle_delta > _ANGLE_TOLERANCE_DEGREES
        or length_delta > _LENGTH_RELATIVE_TOLERANCE
    ):
        return None
    return endpoint_error + angle_delta / 180.0 + length_delta


def _geometry_matches(stored: Any, current: dict[str, Any]) -> bool:
    old = _valid_segments({"segments": stored})
    new = _valid_segments(current)
    if old is None or new is None or len(old) != len(new):
        return False
    # One-to-one minimum-error assignment; no line can satisfy two stored lines.
    candidates = []
    for old_index, old_segment in enumerate(old):
        for new_index, new_segment in enumerate(new):
            distance = _segment_distance(old_segment, new_segment)
            if distance is not None:
                candidates.append((distance, old_index, new_index))
    candidates.sort()
    used_old: set[int] = set()
    used_new: set[int] = set()
    for _distance, old_index, new_index in candidates:
        if old_index not in used_old and new_index not in used_new:
            used_old.add(old_index)
            used_new.add(new_index)
    return len(used_old) == len(old) and len(used_new) == len(new)


def lookup_known_zones(
    path: Path,
    *,
    symbol: str,
    timeframe: str,
    geometry: dict[str, Any],
    price_scale_signature: str = "",
) -> dict[str, Any] | None:
    """Reuse only after strict context, coarse-index, and one-to-one geometry checks."""
    if not isinstance(symbol, str) or not symbol.strip():
        return None
    if not isinstance(timeframe, str) or not timeframe.strip():
        return None
    if not isinstance(price_scale_signature, str) or not price_scale_signature.strip():
        return None
    if _valid_segments(geometry) is None:
        return None
    with _LOCK:
        registry = _read_registry(path)
        # Older records lack verifiable geometry snapshots and are deliberately ignored.
        if registry.get("version") != _MEMORY_VERSION:
            return None
        entries = registry["entries"]
    matches = []
    for key, entry in entries.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("zones"), list):
            continue
        if entry.get("symbol") != symbol.strip().upper():
            continue
        if entry.get("timeframe") != timeframe.strip().lower():
            continue
        if entry.get("price_scale_signature") != price_scale_signature:
            continue
        if _geometry_matches(entry.get("geometry_segments"), geometry):
            matches.append((key, entry))
    # Ambiguous matches are not safe to reuse.
    if len(matches) != 1:
        return None
    key, entry = matches[0]
    return {**entry, "memory_key": key, "memory_match": "verified_near_geometry"}


def remember_zones(
    path: Path,
    *,
    symbol: str,
    timeframe: str,
    geometry: dict[str, Any],
    interpretation: dict[str, Any],
    video_id: int,
    frame_index: int,
    price_scale_signature: str = "",
) -> bool:
    """Persist confident observations with their verifiable source geometry."""
    if not isinstance(symbol, str) or not symbol.strip():
        return False
    if not isinstance(timeframe, str) or not timeframe.strip():
        return False
    if not isinstance(price_scale_signature, str) or not price_scale_signature.strip():
        return False
    segments = _valid_segments(geometry)
    signature = _geometry_signature(geometry)
    if segments is None or signature is None:
        return False
    zones = interpretation.get("zones")
    if not isinstance(zones, list) or not zones:
        return False
    confident = [
        zone for zone in zones
        if isinstance(zone, dict)
        and isinstance(zone.get("confidence"), (int, float))
        and not isinstance(zone.get("confidence"), bool)
        and math.isfinite(float(zone["confidence"]))
        and float(zone["confidence"]) >= 0.80
    ]
    if not confident:
        return False
    key = _identity(symbol, timeframe, signature, price_scale_signature)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        registry = _read_registry(path)
        if registry.get("version") != _MEMORY_VERSION:
            registry = {"version": _MEMORY_VERSION, "entries": {}}
        entries = registry["entries"]
        previous = entries.get(key, {})
        provenance = (
            list(previous.get("provenance", []))
            if isinstance(previous, dict)
            else []
        )
        provenance.append(
            {
                "video_id": video_id,
                "frame_index": frame_index,
                "observed_at": datetime.now(UTC).isoformat(),
            }
        )
        entries[key] = {
            "symbol": symbol.strip().upper(),
            "timeframe": timeframe.strip().lower(),
            "geometry_signature": signature,
            "geometry_segments": segments,
            "price_scale_signature": price_scale_signature,
            "zones": confident,
            "chart_context": str(interpretation.get("chart_context") or "")[:1000],
            "uncertain_items": interpretation.get("uncertain_items", []),
            "source_model": interpretation.get("ai_model"),
            "updated_at": datetime.now(UTC).isoformat(),
            "provenance": provenance[-100:],
        }
        registry["version"] = _MEMORY_VERSION
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(path)
    return True
