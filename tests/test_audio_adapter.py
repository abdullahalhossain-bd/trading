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
    with pytest.raises(audio.AudioProcessingError, match="ffmpeg was not found"):
        audio.extract_audio(tmp_path / "source.mp4", tmp_path / "audio.wav")
