# ruff: noqa: I001
import json
import shutil
import subprocess
import wave
from pathlib import Path

import pytest

from trading_intelligence.video.audio import (
    AudioProcessingError,
    extract_audio,
    extract_audio_chunks,
    probe_audio_metadata,
)


FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
pytestmark = pytest.mark.skipif(not FFMPEG or not FFPROBE, reason="FFmpeg/FFprobe required")


def make_video(path: Path, *, duration: int = 4, audio: str = "sine") -> Path:
    if audio == "none":
        command = [
            FFMPEG,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=320x240:r=10:d={duration}",
            "-c:v",
            "mpeg4",
            "-y",
            str(path),
        ]
    else:
        source = (
            f"anullsrc=channel_layout=mono:sample_rate=44100:duration={duration}"
            if audio == "silent"
            else f"sine=frequency=1000:sample_rate=44100:duration={duration}"
        )
        command = [
            FFMPEG,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=320x240:r=10:d={duration}",
            "-f",
            "lavfi",
            "-i",
            source,
            "-shortest",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-y",
            str(path),
        ]
    subprocess.run(command, check=True, capture_output=True)
    return path


def test_extract_audio_persists_original_stream_metadata_and_checks_duration(tmp_path):
    source = make_video(tmp_path / "source.mp4")
    output = tmp_path / "audio" / "speech.wav"

    assert extract_audio(source, output) == output
    with wave.open(str(output), "rb") as wav:
        assert wav.getframerate() == 16000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getnframes() > 0

    metadata = json.loads(output.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    assert metadata["audio_streams"][0]["codec_name"] == "aac"
    assert metadata["output_codec"] == "pcm_s16le"
    assert metadata["output_sample_rate_hz"] == 16000
    assert metadata["output_channels"] == 1
    assert metadata["output_sha256"]
    assert metadata["duration_difference_seconds"] < 0.1


def test_probe_rejects_video_without_audio(tmp_path):
    source = make_video(tmp_path / "silent_track.mp4", audio="none")
    with pytest.raises(AudioProcessingError, match="no audio stream"):
        probe_audio_metadata(source)


def test_extract_rejects_silent_audio_and_removes_partial_output(tmp_path):
    source = make_video(tmp_path / "silent_audio.mp4", audio="silent")
    output = tmp_path / "speech.wav"
    with pytest.raises(AudioProcessingError, match="silent"):
        extract_audio(source, output)
    assert not output.exists()
    assert not output.with_name("speech.partial.wav").exists()


def test_extract_rejects_duration_mismatch(tmp_path):
    source = make_video(tmp_path / "source.mp4")
    output = tmp_path / "speech.wav"
    with pytest.raises(AudioProcessingError, match="duration mismatch"):
        extract_audio(source, output, expected_duration_seconds=12)
    assert not output.exists()


def test_chunk_extraction_writes_manifest_and_reuses_verified_chunks(tmp_path):
    source = make_video(tmp_path / "longish.mp4", duration=35)
    output_dir = tmp_path / "chunks"
    first = extract_audio_chunks(source, output_dir, chunk_seconds=30)
    assert first["total_chunks"] == 2
    assert first["completed_chunks"] == 2

    chunk_paths = [Path(item["path"]) for item in first["chunks"]]
    mtimes = [path.stat().st_mtime_ns for path in chunk_paths]
    second = extract_audio_chunks(source, output_dir, chunk_seconds=30)
    assert second["completed_chunks"] == 2
    assert [Path(item["path"]).stat().st_mtime_ns for item in second["chunks"]] == mtimes

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_sha256"]
    assert manifest["total_chunks"] == 2
