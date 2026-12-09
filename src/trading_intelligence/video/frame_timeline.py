"""Source presentation-timestamp mapping for sampled video frames.

Frame indices are presentation order, not decode order. This module maps the
existing CFR sample sequence back to the nearest source frame PTS and records
the residual so uncertain mappings remain visible.
"""

from __future__ import annotations

import bisect
import json
import math
import statistics
from pathlib import Path
from typing import Any


class FrameTimelineError(ValueError):
    """Raised for invalid or inconsistent source PTS timelines."""


def parse_ffprobe_frame_pts(output: str) -> list[float]:
    """Parse ffprobe CSV output containing one best_effort_timestamp_time per frame."""
    timestamps: list[float] = []
    for raw in output.splitlines():
        value = raw.strip().split(",", 1)[0]
        if not value or value.upper() == "N/A":
            continue
        try:
            timestamp = float(value)
        except ValueError:
            continue
        if not math.isfinite(timestamp):
            continue
        if timestamps and timestamp < timestamps[-1]:
            raise FrameTimelineError("Source frame PTS values must be non-decreasing.")
        timestamps.append(timestamp)
    if not timestamps:
        raise FrameTimelineError("ffprobe did not return usable source frame PTS values.")
    return timestamps


def build_frame_timeline(
    source_pts_seconds: list[float],
    *,
    fps: float,
    frame_count: int,
    filenames: list[str] | None = None,
    tolerance_ms: float | None = None,
) -> dict[str, Any]:
    """Map sampled output frame indices to source PTS using nearest presentation time."""
    if (
        not isinstance(fps, (int, float))
        or isinstance(fps, bool)
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise FrameTimelineError("fps must be a finite positive number.")
    if not isinstance(frame_count, int) or isinstance(frame_count, bool) or frame_count < 1:
        raise FrameTimelineError("frame_count must be a positive integer.")
    if not source_pts_seconds:
        raise FrameTimelineError("source_pts_seconds cannot be empty.")
    previous = -math.inf
    for pts in source_pts_seconds:
        if not isinstance(pts, (int, float)) or isinstance(pts, bool) or not math.isfinite(pts):
            raise FrameTimelineError("Source PTS values must be finite numbers.")
        if pts < previous:
            raise FrameTimelineError("Source frame PTS values must be non-decreasing.")
        previous = pts
    if filenames is not None and len(filenames) != frame_count:
        raise FrameTimelineError("filenames length must equal frame_count.")

    interval_ms = 1000.0 / float(fps)
    positive_source_intervals = [
        current - previous
        for previous, current in zip(source_pts_seconds, source_pts_seconds[1:], strict=False)
        if current > previous
    ]
    source_frame_interval_ms = (
        statistics.median(positive_source_intervals) * 1000
        if positive_source_intervals
        else interval_ms
    )
    allowed_delta_ms = (
        tolerance_ms
        if tolerance_ms is not None
        else source_frame_interval_ms / 2 + 2.0
    )
    if (
        not isinstance(allowed_delta_ms, (int, float))
        or isinstance(allowed_delta_ms, bool)
        or not math.isfinite(allowed_delta_ms)
        or allowed_delta_ms < 0
    ):
        raise FrameTimelineError("tolerance_ms must be a finite non-negative number.")

    records = []
    for index in range(frame_count):
        target = source_pts_seconds[0] + index / float(fps)
        position = bisect.bisect_left(source_pts_seconds, target)
        candidates = []
        if position < len(source_pts_seconds):
            candidates.append(position)
        if position:
            candidates.append(position - 1)
        nearest_index = min(candidates, key=lambda item: abs(source_pts_seconds[item] - target))
        pts = source_pts_seconds[nearest_index]
        delta_ms = abs(pts - target) * 1000.0
        status = "mapped" if delta_ms <= allowed_delta_ms else "needs_review"
        records.append(
            {
                "frame_index": index + 1,
                "file": filenames[index] if filenames else f"frame_{index + 1:06d}.jpg",
                "sample_target_ms": round(index * interval_ms, 3),
                "source_pts_seconds": round(pts, 9),
                "source_pts_origin_seconds": round(source_pts_seconds[0], 9),
                "timestamp_ms": round((pts - source_pts_seconds[0]) * 1000),
                "source_frame_index": nearest_index,
                "mapping_delta_ms": round(delta_ms, 3),
                "mapping_status": status,
            }
        )

    mapped = sum(item["mapping_status"] == "mapped" for item in records)
    return {
        "schema_version": 1,
        "timestamp_basis": "source_best_effort_presentation_timestamp",
        "mapping_method": "nearest_source_pts_to_cfr_sample_grid",
        "fps": float(fps),
        "frame_count": frame_count,
        "mapped_count": mapped,
        "review_count": frame_count - mapped,
        "mapping_coverage": round(mapped / frame_count, 6),
        "records": records,
        "limitations": [
            (
                "This maps CFR extraction targets to decoded source PTS; "
                "it does not establish market time."
            ),
            "Duplicate source frame indices can occur when sampling above source frame rate.",
            (
                "Default residual tolerance is half the median positive source-frame "
                "interval plus 2 ms."
            ),
            "Large mapping residuals are retained as needs_review, not silently rounded away.",
        ],
    }


def write_frame_timeline(path: Path, timeline: dict[str, Any]) -> None:
    """Atomically write a timeline sidecar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(timeline, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_timeline(frame_dir: Path) -> dict[str, Any] | None:
    path = frame_dir / "frame_timeline.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def load_frame_timestamp(frame_dir: Path, frame_index: int) -> dict[str, Any] | None:
    """Return timestamp metadata for a frame, or None if no valid PTS map exists."""
    if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 1:
        return None
    data = _read_timeline(frame_dir)
    if data is None:
        return None
    records = data.get("records", [])
    if not isinstance(records, list) or frame_index > len(records):
        return None
    record = records[frame_index - 1]
    if not isinstance(record, dict) or record.get("frame_index") != frame_index:
        return None
    timestamp = record.get("timestamp_ms")
    basis = data.get("timestamp_basis")
    if (
        not isinstance(timestamp, int)
        or isinstance(timestamp, bool)
        or timestamp < 0
        or not isinstance(basis, str)
    ):
        return None
    return {
        "timestamp_ms": timestamp,
        "timestamp_basis": basis,
        "pts_mapping_status": record.get("mapping_status"),
        "pts_mapping_delta_ms": record.get("mapping_delta_ms"),
        "source_frame_index": record.get("source_frame_index"),
    }


def load_frame_timestamps(frame_dir: Path) -> dict[int, int]:
    """Load valid playback timestamps keyed by sampled frame index."""
    data = _read_timeline(frame_dir)
    if data is None:
        return {}
    records = data.get("records", [])
    if not isinstance(records, list):
        return {}
    result: dict[int, int] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        index = record.get("frame_index")
        timestamp = record.get("timestamp_ms")
        mapping_status = record.get("mapping_status")
        if (
            mapping_status == "mapped"
            and isinstance(index, int)
            and not isinstance(index, bool)
            and index > 0
            and isinstance(timestamp, int)
            and not isinstance(timestamp, bool)
            and timestamp >= 0
        ):
            result[index] = timestamp
    return result


def build_estimated_frame_timeline(
    *,
    fps: float,
    frame_count: int,
    filenames: list[str] | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Create an explicitly estimated timeline when source PTS cannot be read."""
    if (
        not isinstance(fps, (int, float))
        or isinstance(fps, bool)
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise FrameTimelineError("fps must be a finite positive number.")
    if not isinstance(frame_count, int) or isinstance(frame_count, bool) or frame_count < 1:
        raise FrameTimelineError("frame_count must be a positive integer.")
    if filenames is not None and len(filenames) != frame_count:
        raise FrameTimelineError("filenames length must equal frame_count.")
    records = [
        {
            "frame_index": index + 1,
            "file": filenames[index] if filenames else f"frame_{index + 1:06d}.jpg",
            "sample_target_ms": round(index * 1000 / float(fps), 3),
            "source_pts_seconds": None,
            "timestamp_ms": round(index * 1000 / float(fps)),
            "source_frame_index": None,
            "mapping_delta_ms": None,
            "mapping_status": "not_available",
        }
        for index in range(frame_count)
    ]
    result = {
        "schema_version": 1,
        "timestamp_basis": "constant_rate_playback_estimate",
        "mapping_method": "cfr_index_estimate_fallback",
        "fps": float(fps),
        "frame_count": frame_count,
        "mapped_count": 0,
        "review_count": frame_count,
        "mapping_coverage": 0.0,
        "records": records,
        "limitations": [
            "Source PTS could not be established; timestamps are constant-rate estimates.",
            "This timeline does not establish market time.",
        ],
    }
    if reason:
        result["mapping_error"] = reason[:500]
    return result
