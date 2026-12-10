"""Strict ffprobe-backed validation for uploaded video media."""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from typing import Any

from trading_intelligence.video.ffmpeg import (
    MediaProcessingError,
    probe_video,
)


def _positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed > 0 else None


def _parse_frame_rate(value: Any) -> float | None:
    if not isinstance(value, str) or not value or value in {"N/A", "0/0"}:
        return None
    try:
        parsed = float(Fraction(value))
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def validate_video_file(path: Path) -> dict[str, Any]:
    """Probe and validate a real video container before creating ingestion records.

    Extension and client MIME types are not trusted. A valid upload must contain
    a decodable video stream, positive dimensions, a usable frame rate, and a
    finite positive duration. Audio is optional and is reported separately.
    """
    if not path.is_file():
        raise MediaProcessingError("Uploaded media file is missing.")
    if path.stat().st_size <= 0:
        raise MediaProcessingError("Uploaded media file is empty.")

    metadata = probe_video(path)
    streams = metadata.get("streams")
    if not isinstance(streams, list):
        raise MediaProcessingError("ffprobe did not return a valid stream list.")

    video_streams = [
        stream
        for stream in streams
        if isinstance(stream, dict) and stream.get("codec_type") == "video"
    ]
    if not video_streams:
        raise MediaProcessingError("The uploaded file does not contain a video stream.")

    video = video_streams[0]
    width = _positive_int(video.get("width"))
    height = _positive_int(video.get("height"))
    if width is None or height is None:
        raise MediaProcessingError("The video stream has invalid or missing dimensions.")

    fps = _parse_frame_rate(video.get("avg_frame_rate")) or _parse_frame_rate(
        video.get("r_frame_rate")
    )
    if fps is None:
        raise MediaProcessingError("The video stream has no usable frame rate.")

    duration_ms = metadata.get("duration_ms")
    if (
        not isinstance(duration_ms, (int, float))
        or isinstance(duration_ms, bool)
        or not math.isfinite(float(duration_ms))
        or duration_ms <= 0
    ):
        raise MediaProcessingError("The media container has no valid positive duration.")

    codec = video.get("codec_name")
    if not isinstance(codec, str) or not codec.strip():
        raise MediaProcessingError("The video stream codec could not be identified.")

    format_name = metadata.get("format_name")
    if not isinstance(format_name, str) or not format_name.strip():
        raise MediaProcessingError("The media container format could not be identified.")

    audio_streams = [
        {
            "codec": stream.get("codec_name"),
            "sample_rate": stream.get("sample_rate"),
            "channels": stream.get("channels"),
        }
        for stream in streams
        if isinstance(stream, dict) and stream.get("codec_type") == "audio"
    ]

    return {
        **metadata,
        "container_format": format_name,
        "video": {
            "codec": codec,
            "width": width,
            "height": height,
            "fps": round(fps, 6),
            "avg_frame_rate": video.get("avg_frame_rate"),
            "r_frame_rate": video.get("r_frame_rate"),
        },
        "audio": audio_streams,
        "has_audio": bool(audio_streams),
        "validated": True,
    }
