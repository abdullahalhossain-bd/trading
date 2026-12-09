from types import SimpleNamespace

from scripts.benchmark_speech import _segment_quality


def test_segment_quality_reports_low_confidence_without_dropping_segments() -> None:
    segments = [
        SimpleNamespace(
            start=0.0,
            end=4.0,
            avg_logprob=-1.2,
            no_speech_prob=0.1,
        ),
        SimpleNamespace(
            start=4.0,
            end=12.0,
            avg_logprob=None,
            no_speech_prob=0.8,
        ),
    ]

    result = _segment_quality(segments)

    assert result["avg_segment_logprob"] == -1.2
    assert result["avg_no_speech_probability"] == 0.45
    assert result["low_confidence_segment_count"] == 2
    assert result["max_segment_duration_seconds"] == 8.0


def test_segment_quality_handles_empty_transcript() -> None:
    result = _segment_quality([])

    assert result == {
        "avg_segment_logprob": None,
        "avg_no_speech_probability": None,
        "low_confidence_segment_count": 0,
        "max_segment_duration_seconds": 0.0,
    }
