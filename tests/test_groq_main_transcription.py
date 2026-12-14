"""Tests for selecting Groq in the main video transcription service."""

from types import SimpleNamespace

import pytest

from trading_intelligence.video import transcription


def test_groq_backend_uses_chunked_cloud_transcriber(monkeypatch, tmp_path):
    calls = {}

    def fake_groq(path, **kwargs):
        calls.update(kwargs)
        return [{
            "start_ms": 0,
            "end_ms": 1200,
            "text": "BTCUSD bullish",
            "raw_text": "BTCUSD bullish",
        }]

    monkeypatch.setattr(
        "trading_intelligence.video.cloud_transcriber.transcribe_video_zero_local_ram",
        fake_groq,
        raising=False,
    )
    settings = SimpleNamespace(
        speech_backend="groq",
        groq_api_key="test-key",
        groq_base_url="https://api.groq.com/openai/v1",
        groq_whisper_model="whisper-large-v3-turbo",
        speech_chunk_seconds=300,
    )

    result, provider = transcription._transcribe_with_backend(
        tmp_path / "audio.wav",
        settings=settings,
        model_size="base",
        language=None,
        local_kwargs={},
    )

    assert provider == {"backend": "groq", "model": "whisper-large-v3-turbo"}
    assert calls["api_key"] == "test-key"
    assert result["segments"][0]["text"] == "BTCUSD bullish"
    assert result["segments"][0]["language"] == "unknown"


def test_groq_backend_requires_api_key():
    settings = SimpleNamespace(speech_backend="groq", groq_api_key="")

    with pytest.raises(transcription.SpeechRecognitionUnavailableError, match="GROQ_API_KEY"):
        transcription._transcribe_with_backend(
            "audio.wav",
            settings=settings,
            model_size="base",
            language=None,
            local_kwargs={},
        )


def test_unknown_backend_is_rejected():
    settings = SimpleNamespace(speech_backend="automatic")

    with pytest.raises(ValueError, match="SPEECH_BACKEND"):
        transcription._transcribe_with_backend(
            "audio.wav",
            settings=settings,
            model_size="base",
            language=None,
            local_kwargs={},
        )
