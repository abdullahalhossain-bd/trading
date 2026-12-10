from scripts.evaluate_transcript import error_rate
from trading_intelligence.video.transcription import _validate_transcript


def test_transcript_quality_rejects_empty_and_out_of_range_segments():
    result = {
        "segments": [
            {"start_ms": 0, "end_ms": 1000, "text": "gold"},
            {"start_ms": 9000, "end_ms": 10000, "text": "gold"},
        ]
    }
    validated = _validate_transcript(result, audio_duration=5)
    assert validated["status"] == "completed_needs_review"
    assert "invalid_timestamps" in validated["quality"]["warnings"]
    assert "consecutive_duplicate_segments" in validated["quality"]["warnings"]


def test_empty_transcript_is_completed_needs_review():
    validated = _validate_transcript({"segments": []}, audio_duration=12)
    assert validated["status"] == "completed_needs_review"
    assert validated["quality"]["warnings"] == ["empty_transcript"]


def test_valid_segments_can_complete_without_review():
    validated = _validate_transcript(
        {"segments": [{"start_ms": 0, "end_ms": 900, "text": "gold"}]},
        audio_duration=1,
    )
    assert validated["status"] == "completed"
    assert validated["quality"]["invalid_timestamp_count"] == 0


def test_wer_and_cer_are_reported_with_unicode_normalization():
    wer = error_rate("Gold rises today", "gold rises today")
    cer = error_rate("হ্যালো", "হ্যালো", characters=True)
    assert wer["rate"] == 0
    assert cer["rate"] == 0
    assert error_rate("a b c", "a c")["rate"] == 1 / 3
