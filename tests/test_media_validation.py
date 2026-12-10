from pathlib import Path

import pytest

from trading_intelligence.video import media_validation
from trading_intelligence.video.ffmpeg import MediaProcessingError


def _probe_metadata(**overrides):
    result = {
        "duration_ms": 12_345,
        "format_name": "matroska,webm",
        "size_bytes": 1000,
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "30000/1001",
                "r_frame_rate": "30/1",
            },
            {
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_rate": "48000",
                "channels": 2,
            },
        ],
    }
    result.update(overrides)
    return result


def test_validate_video_file_extracts_container_video_and_audio_metadata(
    monkeypatch, tmp_path
):
    path = tmp_path / "valid.mp4"
    path.write_bytes(b"media")
    monkeypatch.setattr(
        media_validation, "probe_video", lambda _path: _probe_metadata()
    )

    result = media_validation.validate_video_file(path)

    assert result["validated"] is True
    assert result["container_format"] == "matroska,webm"
    assert result["duration_ms"] == 12_345
    assert result["video"] == {
        "codec": "h264",
        "width": 1920,
        "height": 1080,
        "fps": 29.97003,
        "avg_frame_rate": "30000/1001",
        "r_frame_rate": "30/1",
    }
    assert result["has_audio"] is True
    assert result["audio"][0]["codec"] == "aac"


def test_validate_video_file_allows_video_without_audio(monkeypatch, tmp_path):
    path = tmp_path / "silent.mkv"
    path.write_bytes(b"media")
    monkeypatch.setattr(
        media_validation,
        "probe_video",
        lambda _path: _probe_metadata(
            streams=[
                {
                    "codec_type": "video",
                    "codec_name": "hevc",
                    "width": 1280,
                    "height": 720,
                    "avg_frame_rate": "25/1",
                }
            ]
        ),
    )

    result = media_validation.validate_video_file(path)

    assert result["has_audio"] is False
    assert result["audio"] == []
    assert result["video"]["fps"] == 25.0


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"streams": []}, "does not contain a video stream"),
        ({"duration_ms": None}, "positive duration"),
        (
            {
                "streams": [
                    {
                        "codec_type": "video",
                        "codec_name": "h264",
                        "width": 1920,
                        "height": 1080,
                    }
                ]
            },
            "usable frame rate",
        ),
        (
            {
                "streams": [
                    {
                        "codec_type": "video",
                        "codec_name": "h264",
                        "width": 0,
                        "height": 1080,
                        "avg_frame_rate": "30/1",
                    }
                ]
            },
            "dimensions",
        ),
        (
            {
                "streams": [
                    {
                        "codec_type": "video",
                        "width": 1920,
                        "height": 1080,
                        "avg_frame_rate": "30/1",
                    }
                ]
            },
            "codec could not be identified",
        ),
        ({"format_name": None}, "container format"),
    ],
)
def test_validate_video_file_rejects_invalid_media_metadata(
    monkeypatch, tmp_path, overrides, message
):
    path = tmp_path / "invalid.mp4"
    path.write_bytes(b"not-a-real-video")
    monkeypatch.setattr(
        media_validation,
        "probe_video",
        lambda _path: _probe_metadata(**overrides),
    )

    with pytest.raises(MediaProcessingError, match=message):
        media_validation.validate_video_file(path)


def test_validate_video_file_rejects_missing_and_empty_files(tmp_path):
    with pytest.raises(MediaProcessingError, match="missing"):
        media_validation.validate_video_file(tmp_path / "missing.mp4")

    empty = tmp_path / "empty.mp4"
    empty.touch()
    with pytest.raises(MediaProcessingError, match="empty"):
        media_validation.validate_video_file(empty)
