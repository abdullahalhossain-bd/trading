import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from trading_intelligence.video import ffmpeg


def test_probe_video_parses_duration_and_streams(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ffmpeg, "_require_binary", lambda _name: "ffprobe")
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda *args, **kwargs: Mock(
            returncode=0,
            stdout=json.dumps(
                {
                    "format": {"duration": "12.345", "format_name": "mov,mp4", "size": "1000"},
                    "streams": [{"codec_type": "video", "width": 1920, "height": 1080}],
                }
            ),
            stderr="",
        ),
    )

    result = ffmpeg.probe_video(tmp_path / "sample.mp4")

    assert result["duration_ms"] == 12345
    assert result["format_name"] == "mov,mp4"
    assert result["size_bytes"] == 1000
    assert result["streams"][0]["width"] == 1920


def test_frame_extraction_validates_sampling_limits(tmp_path) -> None:
    with pytest.raises(ValueError):
        ffmpeg.extract_frames(Path("video.mp4"), tmp_path, fps=5)

    with pytest.raises(ValueError):
        ffmpeg.extract_frames(Path("video.mp4"), tmp_path, max_frames=0)
