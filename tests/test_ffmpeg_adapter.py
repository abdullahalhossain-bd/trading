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


def test_frame_extraction_clears_stale_files_and_returns_new_frames(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(ffmpeg, "_require_binary", lambda _name: "ffmpeg")
    output_dir = tmp_path / "frames"
    output_dir.mkdir()
    (output_dir / "frame_000009.jpg").write_bytes(b"stale")

    def fake_run(command, **_kwargs):
        pattern = Path(command[-1])
        (pattern.parent / "frame_000001.jpg").write_bytes(b"frame one")
        (pattern.parent / "frame_000002.jpg").write_bytes(b"frame two")
        return Mock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)

    frames = ffmpeg.extract_frames(Path("video.mp4"), output_dir, fps=0.2, max_frames=2)

    assert [path.name for path in frames] == ["frame_000001.jpg", "frame_000002.jpg"]
