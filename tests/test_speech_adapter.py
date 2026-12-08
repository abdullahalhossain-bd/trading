import sys
from pathlib import Path
from types import SimpleNamespace

from trading_intelligence.video import speech


def test_transcribe_audio_returns_timestamped_segments(monkeypatch, tmp_path: Path) -> None:
    class FakeSegment:
        start = 1.25
        end = 2.75
        text = " Buy gold "
        avg_logprob = -0.2
        no_speech_prob = 0.01

    class FakeModel:
        def __init__(self, model_size, device, compute_type):
            assert (model_size, device, compute_type) == ("base", "cpu", "int8")

        def transcribe(self, audio_path, **kwargs):
            assert kwargs["vad_filter"] is True
            return iter([FakeSegment()]), SimpleNamespace(
                language="hi",
                language_probability=0.96,
            )

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))
    result = speech.transcribe_audio(tmp_path / "audio.wav")

    assert result["language"] == "hi"
    assert result["language_probability"] == 0.96
    assert result["segments"][0]["start_ms"] == 1250
    assert result["segments"][0]["end_ms"] == 2750
    assert result["segments"][0]["text"] == "Buy gold"


def test_transcribe_audio_rejects_unknown_model(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(ValueError, match="model_size"):
        speech.transcribe_audio(tmp_path / "audio.wav", model_size="unknown")
