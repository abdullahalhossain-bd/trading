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


def test_probe_video_marks_non_finite_duration_unavailable(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ffmpeg, "_require_binary", lambda _name: "ffprobe")
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda *args, **kwargs: Mock(
            returncode=0,
            stdout=json.dumps(
                {
                    "format": {"duration": "inf", "format_name": "matroska", "size": "10"},
                    "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                }
            ),
            stderr="",
        ),
    )

    result = ffmpeg.probe_video(tmp_path / "invalid-duration.mkv")

    assert result["duration_ms"] is None


def test_frame_extraction_validates_sampling_limits(tmp_path) -> None:
    with pytest.raises(ValueError):
        ffmpeg.extract_frames(Path("video.mp4"), tmp_path, fps=5)

    with pytest.raises(ValueError):
        ffmpeg.extract_frames(Path("video.mp4"), tmp_path, max_frames=0)

    with pytest.raises(ValueError):
        ffmpeg.extract_frames(Path("video.mp4"), tmp_path, chunk_frames=0)


def test_frame_extraction_uses_chunks_and_returns_ordered_frames(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ffmpeg, "_require_binary", lambda _name: "ffmpeg")
    output_dir = tmp_path / "frames"
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        pattern = Path(command[-1])
        count = int(command[command.index("-frames:v") + 1])
        for index in range(1, count + 1):
            (pattern.parent / f"chunk_{index:06d}.jpg").write_bytes(b"\xff\xd8frame\xff\xd9")
        return Mock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)

    frames = ffmpeg.extract_frames(
        Path("video.mp4"), output_dir, fps=0.2, max_frames=5, chunk_frames=2
    )

    assert [path.name for path in frames] == [
        "frame_000001.jpg",
        "frame_000002.jpg",
        "frame_000003.jpg",
        "frame_000004.jpg",
        "frame_000005.jpg",
    ]
    assert len(calls) == 3
    assert calls[0][calls[0].index("-ss") + 1] == "0.000000"
    assert calls[1][calls[1].index("-ss") + 1] == "10.000000"
    assert calls[2][calls[2].index("-ss") + 1] == "20.000000"


def test_frame_extraction_resumes_existing_contiguous_frames(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ffmpeg, "_require_binary", lambda _name: "ffmpeg")
    output_dir = tmp_path / "frames"
    output_dir.mkdir()
    (output_dir / "frame_000001.jpg").write_bytes(b"\xff\xd8existing one\xff\xd9")
    (output_dir / "frame_000002.jpg").write_bytes(b"\xff\xd8existing two\xff\xd9")
    (output_dir / "frame_000009.jpg").write_bytes(b"\xff\xd8orphan\xff\xd9")

    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        pattern = Path(command[-1])
        for index in range(1, 3):
            (pattern.parent / f"chunk_{index:06d}.jpg").write_bytes(b"\xff\xd8new\xff\xd9")
        return Mock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)

    frames = ffmpeg.extract_frames(
        Path("video.mp4"), output_dir, fps=1.0, max_frames=4, chunk_frames=2
    )

    assert [path.name for path in frames] == [
        "frame_000001.jpg",
        "frame_000002.jpg",
        "frame_000003.jpg",
        "frame_000004.jpg",
    ]
    assert len(calls) == 1
    assert calls[0][calls[0].index("-ss") + 1] == "2.000000"
    assert not (output_dir / "frame_000009.jpg").exists()
    assert (output_dir / "frame_000001.jpg").read_bytes() == b"\xff\xd8existing one\xff\xd9"


def test_frame_extraction_preserves_completed_chunks_on_timeout(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ffmpeg, "_require_binary", lambda _name: "ffmpeg")
    output_dir = tmp_path / "frames"

    def fake_run(command, **_kwargs):
        pattern = Path(command[-1])
        for index in range(1, 3):
            (pattern.parent / f"chunk_{index:06d}.jpg").write_bytes(b"\xff\xd8frame\xff\xd9")
        if command[command.index("-ss") + 1] == "2.000000":
            raise ffmpeg.subprocess.TimeoutExpired(command, 1)
        return Mock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)

    with pytest.raises(ffmpeg.MediaProcessingError, match="completed frames were preserved"):
        ffmpeg.extract_frames(Path("video.mp4"), output_dir, fps=1.0, max_frames=4, chunk_frames=2)

    assert sorted(path.name for path in output_dir.glob("frame_*.jpg")) == [
        "frame_000001.jpg",
        "frame_000002.jpg",
    ]


def test_probe_frame_pts_uses_best_effort_timestamps(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ffmpeg, "_require_binary", lambda _name: "ffprobe")
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        return Mock(
            returncode=0,
            stdout="0.000000\n0.033367\n0.066733\n",
            stderr="",
        )

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)
    result = ffmpeg.probe_frame_pts(tmp_path / "sample.mp4")
    assert result == [0.0, 0.033367, 0.066733]
    assert "-show_frames" in calls[0]
    assert any("best_effort_timestamp_time" in item for item in calls[0])


def test_probe_frame_pts_rejects_empty_timestamps(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ffmpeg, "_require_binary", lambda _name: "ffprobe")
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda *args, **kwargs: Mock(returncode=0, stdout="N/A\n", stderr=""),
    )
    with pytest.raises(ffmpeg.MediaProcessingError, match="usable source frame PTS"):
        ffmpeg.probe_frame_pts(tmp_path / "sample.mp4")
