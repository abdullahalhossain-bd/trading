import re
from pathlib import Path
from typing import Any


class EventDetectionUnavailableError(RuntimeError):
    """Raised when the optional OpenCV package is not installed."""


class EventFrameReadError(RuntimeError):
    """Raised when an extracted frame cannot be decoded."""


_FRAME_INDEX = re.compile(r"^frame_(\d+)\.jpg$", re.IGNORECASE)


def detect_visual_events(
    frame_dir: Path,
    *,
    fps: float,
    duplicate_threshold: float = 1.0,
    visual_change_threshold: float = 14.0,
    scene_change_threshold: float = 27.0,
    min_event_gap_seconds: float = 10.0,
    max_frames: int = 5000,
) -> dict[str, Any]:
    """Detect visual-change candidates in timestamped sampled frames.

    Scores are mean absolute grayscale pixel differences on normalized thumbnails.
    They are visual-change scores, not probabilities and not trading signals.
    """
    if not 0.01 <= fps <= 2.0:
        raise ValueError("fps must be between 0.01 and 2.0.")
    if duplicate_threshold < 0 or visual_change_threshold <= duplicate_threshold:
        raise ValueError("Visual-change threshold must exceed the duplicate threshold.")
    if scene_change_threshold <= visual_change_threshold:
        raise ValueError("Scene-change threshold must exceed visual-change threshold.")
    if min_event_gap_seconds < 0:
        raise ValueError("min_event_gap_seconds cannot be negative.")
    if not 1 <= max_frames <= 5000:
        raise ValueError("max_frames must be between 1 and 5000.")

    try:
        import cv2
    except ImportError as exc:
        raise EventDetectionUnavailableError(
            "OpenCV is required. Install it with: pip install -e '.[video]'"
        ) from exc

    indexed_paths = []
    for path in frame_dir.glob("frame_*.jpg"):
        match = _FRAME_INDEX.match(path.name)
        if match:
            indexed_paths.append((int(match.group(1)), path))
    frame_paths = [path for _, path in sorted(indexed_paths)[:max_frames]]
    if not frame_paths:
        raise EventFrameReadError("No extracted frame_*.jpg files were found.")

    previous_gray = None
    previous_index = None
    last_event_ms = -round(min_event_gap_seconds * 1000)
    duplicate_count = 0
    events: list[dict[str, Any]] = []
    processed_count = 0

    for frame_path in frame_paths:
        match = _FRAME_INDEX.match(frame_path.name)
        assert match is not None
        frame_index = int(match.group(1))
        frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise EventFrameReadError(f"OpenCV could not decode frame: {frame_path.name}")

        height, width = frame.shape[:2]
        if not height or not width:
            raise EventFrameReadError(f"Frame has invalid dimensions: {frame_path.name}")
        resized = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        processed_count += 1

        if previous_gray is None:
            previous_gray = gray
            previous_index = frame_index
            continue

        difference = cv2.absdiff(gray, previous_gray)
        change_score = float(cv2.mean(difference)[0])
        timestamp_ms = round((frame_index - 1) * 1000 / fps)

        if change_score <= duplicate_threshold:
            duplicate_count += 1
            continue

        if change_score >= visual_change_threshold:
            event_type = (
                "scene_change_candidate"
                if change_score >= scene_change_threshold
                else "visual_change_candidate"
            )
            if timestamp_ms - last_event_ms >= min_event_gap_seconds * 1000:
                events.append(
                    {
                        "event_type": event_type,
                        "timestamp_ms": timestamp_ms,
                        "description": (
                            "Large visual transition candidate; inspect the source frame "
                            "before assigning trading meaning."
                            if event_type == "scene_change_candidate"
                            else "Significant visual change candidate; inspect the source frame."
                        ),
                        "payload": {
                            "detector": "opencv_frame_difference_v1",
                            "change_score": round(change_score, 4),
                            "score_type": "mean_absolute_grayscale_difference_0_255",
                            "previous_frame": (
                                f"frame_{previous_index:06d}.jpg"
                                if previous_index is not None
                                else None
                            ),
                            "current_frame": frame_path.name,
                            "visual_only": True,
                            "trading_interpretation": "unverified",
                        },
                    }
                )
                last_event_ms = timestamp_ms

        previous_gray = gray
        previous_index = frame_index

    return {
        "processed_frame_count": processed_count,
        "duplicate_frame_count": duplicate_count,
        "candidate_event_count": len(events),
        "events": events,
        "detector": "opencv_frame_difference_v1",
        "thresholds": {
            "duplicate_threshold": duplicate_threshold,
            "visual_change_threshold": visual_change_threshold,
            "scene_change_threshold": scene_change_threshold,
            "min_event_gap_seconds": min_event_gap_seconds,
        },
    }
