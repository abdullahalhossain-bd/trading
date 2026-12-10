import sys
from types import SimpleNamespace

import pytest

from trading_intelligence.video import speech, speech_runtime


def test_quality_diagnostics_flag_but_never_remove_suspicious_segments():
    segments = [
        {"text": "gold", "avg_logprob": -0.2, "no_speech_prob": 0.01},
        {"text": "you you you", "avg_logprob": -0.4, "no_speech_prob": 0.1},
        {"text": "you you you", "avg_logprob": -1.2, "no_speech_prob": 0.7},
    ]

    result = speech._speech_quality_diagnostics(segments)

    assert result["segment_count"] == 3
    assert result["low_confidence_segment_count"] == 1
    assert result["high_no_speech_probability_segment_count"] == 1
    assert result["repeated_text_candidate_count"] == 2
    assert result["flagged_segment_indices"] == [1, 2]
    assert result["review_required"] is True
    assert result["policy"] == "flag_only_never_auto_delete"
    assert len(segments) == 3


def test_transcribe_audio_supports_no_prompt_and_returns_quality_flags(monkeypatch, tmp_path):
    class FakeSegment:
        start = 0.0
        end = 1.0
        text = "you you you"
        avg_logprob = -1.2
        no_speech_prob = 0.7

    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio_path, **kwargs):
            assert kwargs["initial_prompt"] is None
            return iter([FakeSegment()]), SimpleNamespace(
                language="en", language_probability=0.91
            )

    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=4 * 1024 * 1024 * 1024),
    )
    monkeypatch.setattr(
        speech, "_split_audio", lambda *args: [tmp_path / "chunk_00000.wav"]
    )
    monkeypatch.setitem(
        sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel)
    )
    speech_runtime.clear_whisper_model_cache()
    try:
        result = speech.transcribe_audio(
            tmp_path / "audio.wav",
            parallel_workers=1,
            prompt_mode="none",
        )
    finally:
        speech_runtime.clear_whisper_model_cache()

    assert result["recognition_guidance"] == "none"
    assert len(result["segments"]) == 1
    assert result["quality_diagnostics"]["review_required"] is True
    assert result["quality_diagnostics"]["flagged_segment_indices"] == [0]


def test_transcribe_audio_rejects_unknown_prompt_mode(tmp_path):
    with pytest.raises(ValueError, match="prompt_mode"):
        speech.transcribe_audio(tmp_path / "audio.wav", prompt_mode="unknown")
