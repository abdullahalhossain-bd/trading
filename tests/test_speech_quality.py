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

    import numpy as np

    monkeypatch.setattr(
        speech,
        "_decode_audio",
        lambda _path: np.ones(30 * 16000, dtype=np.float32),
    )
    monkeypatch.setattr(
        speech,
        "_window_probabilities",
        lambda _model, _window: {"en": 1.0},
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
            language_hints=("en",),
            language_window_seconds=0,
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


def test_coverage_diagnostics_ignore_gaps_explained_by_silence():
    segments = [
        {"start_ms": 0, "end_ms": 10000, "text": "hello"},
        {"start_ms": 50000, "end_ms": 60000, "text": "world"},
    ]
    result = speech._speech_coverage_diagnostics(
        segments, 60.0, [{"start_seconds": 10.0, "end_seconds": 50.0}]
    )
    assert result["unexplained_gap_count"] == 0
    assert result["review_required"] is False


def test_coverage_diagnostics_flags_long_gaps_not_explained_by_silence():
    segments = [
        {"start_ms": 0, "end_ms": 5000, "text": "hello"},
        {"start_ms": 45000, "end_ms": 50000, "text": "world"},
    ]
    result = speech._speech_coverage_diagnostics(
        segments, 50.0, [{"start_seconds": 10.0, "end_seconds": 15.0}]
    )
    assert result["unexplained_gap_count"] == 1
    assert result["unexplained_gaps"][0]["start_seconds"] == 5.0
    assert result["unexplained_gaps"][0]["end_seconds"] == 45.0
    assert result["review_required"] is True


def test_coverage_diagnostics_reports_unavailable_without_duration():
    result = speech._speech_coverage_diagnostics([], None, [])
    assert result["available"] is False

def test_boundary_merge_removes_only_near_identical_overlapping_segments():
    segments = [
        {"start_ms": 9900, "end_ms": 11200, "text": "buy gold", "avg_logprob": -0.8},
        {"start_ms": 10000, "end_ms": 11100, "text": "Buy   Gold", "avg_logprob": -0.2},
        {"start_ms": 11250, "end_ms": 12000, "text": "sell gold", "avg_logprob": -0.1},
        {"start_ms": 13000, "end_ms": 14000, "text": "buy gold", "avg_logprob": -0.1},
    ]

    merged, duplicates = speech._merge_overlapping_segments(segments)

    assert duplicates == 1
    assert len(merged) == 3
    assert merged[0]["avg_logprob"] == -0.2
    assert merged[1]["text"] == "sell gold"
    assert merged[2]["start_ms"] == 13000


def test_boundary_merge_keeps_different_text_even_when_timestamps_overlap():
    segments = [
        {"start_ms": 10000, "end_ms": 12000, "text": "buy gold", "avg_logprob": -0.2},
        {"start_ms": 10500, "end_ms": 12500, "text": "sell gold", "avg_logprob": -0.1},
    ]

    merged, duplicates = speech._merge_overlapping_segments(segments)

    assert duplicates == 0
    assert len(merged) == 2



def test_low_memory_profile_adapts_chunk_workers_and_reserve(monkeypatch):
    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=750 * 1024 * 1024),
    )

    profile = speech_runtime.low_memory_profile(
        requested_chunk_seconds=300,
        requested_workers=4,
        requested_min_available_ram_mb=1536,
    )

    assert profile == {
        "available_ram_mb": 750,
        "chunk_seconds": 30,
        "parallel_workers": 1,
        "min_available_ram_mb": 512,
        "low_memory_mode": True,
    }


def test_medium_memory_profile_uses_one_worker_and_bounded_chunk(monkeypatch):
    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=1500 * 1024 * 1024),
    )

    profile = speech_runtime.low_memory_profile(
        requested_chunk_seconds=300,
        requested_workers=4,
        requested_min_available_ram_mb=1536,
    )

    assert profile["chunk_seconds"] == 60
    assert profile["parallel_workers"] == 1
    assert profile["min_available_ram_mb"] == 768
    assert profile["low_memory_mode"] is True


def test_normal_memory_profile_preserves_requested_settings(monkeypatch):
    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=3 * 1024 * 1024 * 1024),
    )

    profile = speech_runtime.low_memory_profile(
        requested_chunk_seconds=300,
        requested_workers=2,
        requested_min_available_ram_mb=1536,
    )

    assert profile["chunk_seconds"] == 300
    assert profile["parallel_workers"] == 2
    assert profile["min_available_ram_mb"] == 1536
    assert profile["low_memory_mode"] is False
