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

    assert boundaries == pytest.approx([0.0, 29.2, 61.5, 90.0])
    assert sum(
        right - left
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True)
    ) == pytest.approx(90.0)


def test_chunk_boundary_planner_keeps_nominal_boundary_without_nearby_silence():
    boundaries = audio._plan_chunk_boundaries(
        75.0, 30, [], search_window_seconds=5.0
    )

    assert boundaries == [0.0, 30.0, 60.0, 75.0]



def test_extract_audio_chunks_persists_half_second_overlap_and_core_coverage(
    monkeypatch, tmp_path: Path
):
    from types import SimpleNamespace

    monkeypatch.setattr(
        audio,
        "probe_audio_metadata",
        lambda *_args, **_kwargs: {
            "source_duration_seconds": 60.0,
            "audio_duration_seconds": 60.0,
        },
    )
    monkeypatch.setattr(audio, "_sha256", lambda *_args: "stable-hash")
    monkeypatch.setattr(
        audio,
        "_detect_silence_intervals",
        lambda *_args, **_kwargs: [
            {"start_seconds": 29.5, "end_seconds": 30.5}
        ],
    )
    monkeypatch.setattr(audio, "_binary", lambda _name: "ffmpeg")

    def fake_run(command, _timeout):
        duration = float(command[command.index("-t") + 1])
        Path(command[-1]).write_text(str(duration), encoding="utf-8")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(audio, "_run", fake_run)
    monkeypatch.setattr(
        audio,
        "_wav_info",
        lambda path: {
            "duration_seconds": float(Path(path).read_text(encoding="utf-8")),
            "sample_rate_hz": 16000,
            "channels": 1,
            "sample_width_bytes": 2,
        },
    )

    manifest = audio.extract_audio_chunks(
        tmp_path / "source.wav",
        tmp_path / "chunks",
        chunk_seconds=30,
        overlap_seconds=0.5,
    )

    assert len(manifest["chunks"]) == 2
    assert manifest["chunks"][0]["duration_seconds"] == pytest.approx(30.25)
    assert manifest["chunks"][1]["start_seconds"] == pytest.approx(29.75)
    assert manifest["chunks"][1]["duration_seconds"] == pytest.approx(30.25)
    assert manifest["chunks"][0]["core_end_seconds"] == pytest.approx(30.0)
    assert manifest["chunks"][1]["core_start_seconds"] == pytest.approx(30.0)
    assert manifest["overlap_seconds"] == 0.5
