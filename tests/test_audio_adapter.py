from pathlib import Path

import pytest

from trading_intelligence.video import audio


def test_extract_audio_builds_safe_ffmpeg_command(monkeypatch, tmp_path: Path) -> None:
    calls = {}

    class Result:
        returncode = 0
        stderr = ""

    def fake_run(command, **kwargs):
        calls["command"] = command
        calls["kwargs"] = kwargs
        Path(command[-1]).write_bytes(b"wav")
        return Result()

    monkeypatch.setattr(audio.shutil, "which", lambda _: "ffmpeg")
    monkeypatch.setattr(
        audio,
        "probe_audio_metadata",
        lambda *_args, **_kwargs: {
            "audio_duration_seconds": 3.0,
            "source_duration_seconds": 3.0,
            "audio_streams": [{}],
        },
    )
    monkeypatch.setattr(
        audio,
        "_wav_info",
        lambda *_args: {
            "duration_seconds": 3.0,
            "sample_rate_hz": 16000,
            "channels": 1,
            "sample_width_bytes": 2,
            "frames": 48000,
        },
    )
    monkeypatch.setattr(
        audio, "_detect_silence", lambda *_args, **_kwargs: {"mean_volume_db": "-20"}
    )
    monkeypatch.setattr(audio, "_sha256", lambda *_args: "test-sha256")
    monkeypatch.setattr(audio.subprocess, "run", fake_run)
    output = tmp_path / "audio" / "speech.wav"

    assert audio.extract_audio(tmp_path / "source.mp4", output) == output
    assert output.read_bytes() == b"wav"
    assert "-map" in calls["command"]
    assert "0:a:0" in calls["command"]
    assert calls["command"][calls["command"].index("-ar") + 1] == "16000"
    assert calls["kwargs"]["timeout"] == 3600


def test_extract_audio_reports_missing_ffmpeg(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(audio.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        audio,
        "probe_audio_metadata",
        lambda *_args, **_kwargs: {
            "audio_duration_seconds": 3.0,
            "source_duration_seconds": 3.0,
            "audio_streams": [{}],
        },
    )
    with pytest.raises(audio.AudioProcessingError, match="ffmpeg was not found"):
        audio.extract_audio(tmp_path / "source.mp4", tmp_path / "audio.wav")



def test_chunk_boundary_planner_prefers_nearby_silence_without_dropping_time():
    boundaries = audio._plan_chunk_boundaries(
        90.0,
        30,
        [
            {"start_seconds": 28.8, "end_seconds": 29.6},
            {"start_seconds": 61.0, "end_seconds": 62.0},
        ],
        search_window_seconds=5.0,
    )

    assert boundaries == [0.0, 29.2, 61.5, 90.0]
    assert sum(
        right - left for left, right in zip(boundaries, boundaries[1:])
    ) == 90.0


def test_chunk_boundary_planner_keeps_nominal_boundary_without_nearby_silence():
    boundaries = audio._plan_chunk_boundaries(
        75.0, 30, [], search_window_seconds=5.0
    )

    assert boundaries == [0.0, 30.0, 60.0, 75.0]
