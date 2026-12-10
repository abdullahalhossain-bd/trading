"""Persistent, conservative memory for previously interpreted chart zones."""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_LOCK = threading.RLock()
_MEMORY_VERSION = 1


def _geometry_signature(geometry: dict[str, Any]) -> str:
    """Fingerprint stable line-layout features; exact match is intentionally conservative."""
    features = []
    for segment in geometry.get("segments", []):
        try:
            angle = float(segment["angle_degrees"])
            x1, y1 = float(segment["x1"]), float(segment["y1"])
            x2, y2 = float(segment["x2"]), float(segment["y2"])
            length = float(segment["length_px"])
        except (KeyError, TypeError, ValueError):
            continue
        features.append({
            "angle": round(angle / 5) * 5,
            "x1": round(x1 / 0.04) * 0.04,
            "y1": round(y1 / 0.04) * 0.04,
            "x2": round(x2 / 0.04) * 0.04,
            "y2": round(y2 / 0.04) * 0.04,
            "length": round(length / 20) * 20,
        })
    features.sort(key=lambda item: (item["angle"], item["y1"], item["x1"], item["x2"]))
    raw = json.dumps(features, sort_keys=True, separators=(",", ":"))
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


def _identity(symbol: str, timeframe: str, signature: str) -> str:
    normalized = "|".join((symbol.strip().upper(), timeframe.strip().lower(), signature))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def lookup_known_zones(
    path: Path, *, symbol: str, timeframe: str, geometry: dict[str, Any]
) -> dict[str, Any] | None:
    """Return a previously AI-verified observation only for an exact context fingerprint."""
    if not symbol.strip() or not timeframe.strip():
        return None
    signature = _geometry_signature(geometry)
    if not geometry.get("segments"):
        return None
    key = _identity(symbol, timeframe, signature)
    with _LOCK:
        entry = _read_registry(path)["entries"].get(key)
    if not isinstance(entry, dict) or not isinstance(entry.get("zones"), list):
        return None
    return {**entry, "memory_key": key, "memory_match": "exact_context_and_geometry"}


def remember_zones(
    path: Path,
    *,
    symbol: str,
    timeframe: str,
    geometry: dict[str, Any],
    interpretation: dict[str, Any],
    video_id: int,
    frame_index: int,
) -> bool:
    """Persist confident semantic observations; never cache empty/low-confidence output."""
    if not symbol.strip() or not timeframe.strip() or not geometry.get("segments"):
        return False
    zones = interpretation.get("zones")
    if not isinstance(zones, list) or not zones:
        return False
    confident = [
        zone for zone in zones
        if isinstance(zone, dict)
        and isinstance(zone.get("confidence"), (int, float))
        and not isinstance(zone.get("confidence"), bool)
        and float(zone["confidence"]) >= 0.80
    ]
    if not confident:
        return False
    signature = _geometry_signature(geometry)
    key = _identity(symbol, timeframe, signature)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        registry = _read_registry(path)
        entries = registry["entries"]
        previous = entries.get(key, {})
        provenance = list(previous.get("provenance", []))
        provenance.append({
            "video_id": video_id,
            "frame_index": frame_index,
            "observed_at": datetime.now(UTC).isoformat(),
        })
        entries[key] = {
            "symbol": symbol.strip().upper(),
            "timeframe": timeframe.strip(),
            "geometry_signature": signature,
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
