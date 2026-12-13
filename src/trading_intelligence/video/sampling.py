"""Duration-aware frame sampling plans for time-sensitive chart analysis."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def plan_frame_sampling(
    duration_ms: int | None,
    *,
    target_fps: float = 1.0,
    max_frames: int = 5000,
) -> dict[str, Any]:
    """Plan near-1 FPS extraction without exceeding the frame budget.

    The returned FPS is constant-rate and therefore gives estimated playback
    timestamps. Variable-frame-rate media still requires source-PTS mapping
    before sub-second market-time synchronization can be claimed.
    """
    if not isinstance(target_fps, (int, float)) or isinstance(target_fps, bool):
        raise ValueError("target_fps must be a number.")
    if not 0.01 <= float(target_fps) <= 2.0:
        raise ValueError("target_fps must be between 0.01 and 2.0.")
    if not isinstance(max_frames, int) or isinstance(max_frames, bool):
        raise ValueError("max_frames must be an integer.")
    if not 1 <= max_frames <= 5000:
        raise ValueError("max_frames must be between 1 and 5000.")
    if duration_ms is not None and (
        not isinstance(duration_ms, int) or isinstance(duration_ms, bool) or duration_ms <= 0
    ):
        raise ValueError("duration_ms must be a positive integer or None.")

    fps = float(target_fps)
    if duration_ms is not None:
        duration_seconds = duration_ms / 1000
        fps = min(fps, max_frames / duration_seconds)

    if fps < 0.01:
        raise ValueError(
            "Video duration exceeds the supported sampling budget; "
            "increase max_frames or use chunked extraction."
        )

    estimated_frames = max_frames
    if duration_ms is not None:
        estimated_frames = min(max_frames, math.ceil(duration_ms * fps / 1000))

    return {
        "fps": round(fps, 6),
        "max_frames": max_frames,
        "estimated_frame_count": estimated_frames,
        "target_fps": float(target_fps),
        "timestamp_basis": "source_pts_pending_post_extraction",
        "source_pts_mapping": "ffprobe_best_effort_timestamp_time",
    }


def select_chart_ocr_frame_indices(
    frame_count: int,
    *,
    fps: float,
    event_frame_indices: list[int] | None = None,
    interval_seconds: float = 10.0,
    max_frames: int = 800,
) -> list[int]:
    """Select a bounded OCR set with regular coverage plus visual-change frames."""
    if not isinstance(frame_count, int) or isinstance(frame_count, bool) or frame_count < 0:
        raise ValueError("frame_count must be a non-negative integer.")
    if (
        not isinstance(fps, (int, float))
        or isinstance(fps, bool)
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError("fps must be a finite positive number.")
    if (
        not isinstance(interval_seconds, (int, float))
        or isinstance(interval_seconds, bool)
        or not math.isfinite(interval_seconds)
        or interval_seconds <= 0
    ):
        raise ValueError("interval_seconds must be a finite positive number.")
    if not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames < 1:
        raise ValueError("max_frames must be a positive integer.")
    if frame_count == 0:
        return []

    stride = max(1, round(float(fps) * interval_seconds))
    regular = set(range(1, frame_count + 1, stride))
    events = {
        index
        for index in (event_frame_indices or [])
        if isinstance(index, int) and not isinstance(index, bool) and 1 <= index <= frame_count
    }
    selected = sorted(regular | events)
    if len(selected) <= max_frames:
        return selected

    # Preserve event frames first; fill remaining capacity with evenly spaced coverage.
    priority = sorted(events)
    if len(priority) >= max_frames:
        positions = [
            round(i * (len(priority) - 1) / max(max_frames - 1, 1)) for i in range(max_frames)
        ]
        return sorted({priority[position] for position in positions})
    remaining = max_frames - len(priority)
    candidates = [index for index in selected if index not in events]
    if remaining and candidates:
        positions = [
            round(i * (len(candidates) - 1) / max(remaining - 1, 1)) for i in range(remaining)
        ]
        priority.extend(candidates[position] for position in positions)
    return sorted(set(priority))[:max_frames]



def compute_chart_marking_signature(frame_path: Path) -> Any:
    """Compute a compact grayscale fingerprint excluding live price/time axes."""
    import cv2

    image = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        return None
    height, width = image.shape[:2]
    # Exclude the right 12% price axis and bottom 8% time axis.
    roi = image[: max(1, int(height * 0.92)), : max(1, int(width * 0.88))]
    return cv2.resize(roi, (64, 36), interpolation=cv2.INTER_AREA)


def is_new_chart_marking(
    prev_sig: Any,
    curr_sig: Any,
    *,
    diff_threshold: float = 4.5,
) -> bool:
    """Return True when chart markings, drawings, or symbol/timeframe changed."""
    import numpy as np

    if prev_sig is None or curr_sig is None:
        return True
    mean_abs_diff = float(
        np.mean(np.abs(curr_sig.astype(np.float32) - prev_sig.astype(np.float32)))
    )
    return mean_abs_diff > diff_threshold


def group_frames_by_chart_state(
    frame_paths: list[Path],
    *,
    diff_threshold: float = 4.5,
) -> list[dict[str, Any]]:
    """Group consecutive frames with unchanged markings into chart states.

    Each group picks a stabilized representative frame (2nd frame if available)
    so mid-drawing frames are avoided.
    """
    states: list[dict[str, Any]] = []
    prev_sig = None
    current_group: list[Path] = []

    for path in frame_paths:
        sig = compute_chart_marking_signature(path)
        if not current_group or is_new_chart_marking(prev_sig, sig, diff_threshold=diff_threshold):
            if current_group:
                rep = current_group[1] if len(current_group) > 1 else current_group[0]
                states.append(
                    {
                        "state_id": len(states) + 1,
                        "representative_frame": rep,
                        "frames": current_group,
                    }
                )
            current_group = [path]
        else:
            current_group.append(path)
        prev_sig = sig

    if current_group:
        rep = current_group[1] if len(current_group) > 1 else current_group[0]
        states.append(
            {
                "state_id": len(states) + 1,
                "representative_frame": rep,
                "frames": current_group,
            }
        )
    return states
