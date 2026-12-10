from trading_intelligence.video.transcript_chart_context import (
    transcript_context_for_frame,
)


def test_sweep_and_fib_wick_context_are_separate_cues():
    segments = [
        {
            "start_ms": 10_000,
            "end_ms": 12_000,
            "text": "This is a sweep. The wick is very large.",
        },
        {
            "start_ms": 12_500,
            "end_ms": 14_000,
            "text": "I'm marking 60 percent on the wick using Fibonacci.",
        },
    ]

    result = transcript_context_for_frame(segments, 13_000)

    assert result["cues"] == [
        "possible_wick_sweep_discussion",
        "fib_or_percentage_wick_measurement_discussion",
        "fib_levels_discussion",
    ]
    assert len(result["evidence"]) == 2
    assert result["interpretation"] == "speech_context_only_not_visual_confirmation"


def test_liquidity_sweep_requires_nearby_transcript():
    segments = [
        {
            "start_ms": 1_000,
            "end_ms": 2_000,
            "text": "Liquidity was swept with a long wick.",
        }
    ]

    result = transcript_context_for_frame(segments, 1_500)

    assert "liquidity_sweep_discussion" in result["cues"]


def test_distant_segments_are_not_attached():
    segments = [
        {"start_ms": 50_000, "end_ms": 52_000, "text": "This is a wick sweep."}
    ]

    result = transcript_context_for_frame(segments, 1_000, window_ms=5_000)

    assert result["status"] == "no_nearby_transcript"
    assert result["evidence"] == []
    assert result["cues"] == []


def test_invalid_segments_are_ignored_and_negative_time_rejected():
    segments = [
        {"start_ms": "bad", "end_ms": 2_000, "text": "wick sweep"},
        {"start_ms": 1_000, "end_ms": 2_000, "text": ""},
    ]

    result = transcript_context_for_frame(segments, 1_500)
    assert result["evidence"] == []

    try:
        transcript_context_for_frame([], -1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative frame timestamp must fail")
