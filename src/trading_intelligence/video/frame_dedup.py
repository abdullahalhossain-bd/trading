"""dHash-based visual keyframe selection for extracted chart frames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2


@dataclass(frozen=True)
class SelectedKeyframe:
    frame_index: int
    timestamp_ms: int
    frame_path: str
    dhash_int: int
    hamming_distance: int
    reason: str


def compute_dhash(image_path: str | Path, hash_size: int = 8) -> int:
    """Return a compact difference hash; default output is a 64-bit integer."""
    if not isinstance(hash_size, int) or isinstance(hash_size, bool) or not 1 <= hash_size <= 16:
        raise ValueError("hash_size must be an integer between 1 and 16.")
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        raise ValueError(f"Could not read frame image: {image_path}")
    resized = cv2.resize(
        image, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA
    )
    differences = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in differences.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return the number of differing bits in two non-negative hashes."""
    if not isinstance(hash_a, int) or not isinstance(hash_b, int):
        raise TypeError("Hashes must be integers.")
    if hash_a < 0 or hash_b < 0:
        raise ValueError("Hashes must be non-negative.")
    return (hash_a ^ hash_b).bit_count()


def select_chart_keyframes(
    extracted_frames: Iterable[dict[str, Any]],
    *,
    min_hamming_distance: int = 6,
    max_gap_ms: int = 30_000,
    min_interval_ms: int = 1_500,
) -> list[SelectedKeyframe]:
    """Select visual changes plus periodic refresh frames from chronological input."""
    if not isinstance(min_hamming_distance, int) or isinstance(min_hamming_distance, bool) or not 1 <= min_hamming_distance <= 64:
        raise ValueError("min_hamming_distance must be between 1 and 64.")
    if not isinstance(max_gap_ms, int) or isinstance(max_gap_ms, bool) or max_gap_ms < 1:
        raise ValueError("max_gap_ms must be a positive integer.")
    if not isinstance(min_interval_ms, int) or isinstance(min_interval_ms, bool) or min_interval_ms < 0:
        raise ValueError("min_interval_ms must be a non-negative integer.")

    selected: list[SelectedKeyframe] = []
    last_hash: int | None = None
    last_timestamp: int | None = None
    for item in extracted_frames:
        try:
            frame_index = int(item["frame_index"])
            timestamp_ms = int(item["timestamp_ms"])
            frame_path = str(item["path"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Each frame requires frame_index, timestamp_ms, and path.") from exc
        if frame_index < 1 or timestamp_ms < 0 or not frame_path:
            raise ValueError("Frame index/path must be valid and timestamp_ms non-negative.")
        if last_timestamp is not None and timestamp_ms < last_timestamp:
            raise ValueError("extracted_frames must be ordered by non-decreasing timestamp.")
        try:
            current_hash = compute_dhash(frame_path)
        except ValueError:
            # A damaged/missing image must not abort analysis of the whole chunk.
            continue
        if last_hash is None or last_timestamp is None:
            selected.append(SelectedKeyframe(frame_index, timestamp_ms, frame_path, current_hash, 64, "initial"))
            last_hash, last_timestamp = current_hash, timestamp_ms
            continue
        elapsed = timestamp_ms - last_timestamp
        distance = hamming_distance(last_hash, current_hash)
        if distance >= min_hamming_distance and elapsed >= min_interval_ms:
            reason = "visual_change"
        elif elapsed >= max_gap_ms:
            reason = "max_gap_refresh"
        else:
            continue
        selected.append(SelectedKeyframe(frame_index, timestamp_ms, frame_path, current_hash, distance, reason))
        last_hash, last_timestamp = current_hash, timestamp_ms
    return selected
