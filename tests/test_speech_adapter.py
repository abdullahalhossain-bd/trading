from pathlib import Path

import pytest

from trading_intelligence.video import speech


def test_transcribe_audio_requires_optional_dependency(monkeypatch, tmp_path: Path) -> None:
    import builtins

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "faster_whisper":
            raise ImportError("not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(
        speech.SpeechRecognitionUnavailableError,
        match="pip install -e",
    ):
        speech.transcribe_audio(tmp_path / "audio.wav")


def test_transcribe_audio_rejects_unknown_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="model_size"):
        speech.transcribe_audio(tmp_path / "audio.wav", model_size="unknown")
