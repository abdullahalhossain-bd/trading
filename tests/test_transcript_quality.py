from scripts.benchmark_speech import evaluate_reference
from scripts.evaluate_transcript import error_rate
from trading_intelligence.video.language_detection import analyze_script_quality
from trading_intelligence.video.transcript_formatting import format_timestamped_transcript
from trading_intelligence.video.transcript_refinement import refine_segments
from trading_intelligence.video.transcript_validation import diagnose_segments, evaluate_transcript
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


def test_enabled_word_alignment_with_missing_words_requires_review():
    validated = _validate_transcript(
        {
            "word_timestamps": True,
            "segments": [{"start_ms": 0, "end_ms": 900, "text": "gold", "words": []}],
        },
        audio_duration=1,
    )

    assert validated["status"] == "completed_needs_review"
    assert "incomplete_word_alignment" in validated["quality"]["warnings"]
    assert validated["quality"]["word_alignment_coverage"] == 0.0


def test_wer_and_cer_are_reported_with_unicode_normalization():
    wer = error_rate("Gold rises today", "gold rises today")
    cer = error_rate("হ্যালো", "হ্যালো", characters=True)
    assert wer["rate"] == 0
    assert cer["rate"] == 0
    assert error_rate("a b c", "a c")["rate"] == 1 / 3


def test_multilingual_script_diagnostics_detect_hindi_latin_mismatch():
    result = analyze_script_quality([{"text": "namaste dosto"}], "hi")
    assert result["script_mismatch_segment_indices"] == [0]
    assert result["script_mismatch_segment_count"] == 1


def test_multilingual_script_diagnostics_allow_code_switching():
    result = analyze_script_quality([{"text": "आज gold buy करना है"}], "hi")
    assert result["script_mismatch_segment_count"] == 0
    assert result["script_distribution"]["latin"] > 0


def test_refinement_preserves_raw_asr_text():
    original = [{"text": "  hello\n gold  "}]
    refined = refine_segments(original)
    assert refined[0]["text"] == original[0]["text"]
    assert refined[0]["display_text"] == "hello gold"


def test_timestamped_transcript_formatter_creates_readable_paragraphs():
    rendered = format_timestamped_transcript(
        [
            {"start_ms": 1000, "end_ms": 2500, "text": " hello "},
            {"start_ms": 3661000, "end_ms": 3663000, "text": "gold"},
        ]
    )
    assert rendered == "[00:00:01 - 00:00:02] hello\n\n[01:01:01 - 01:01:03] gold\n"


def test_segment_diagnostics_flag_review_candidates_without_deleting_text():
    diagnostics = diagnose_segments(
        [
            {"start": 0, "end": 40, "text": "same", "avg_logprob": -1.5},
            {"start": 40, "end": 41, "text": "same", "no_speech_prob": 0.7},
        ]
    )
    assert diagnostics["long_segment_review_count"] == 1
    assert diagnostics["consecutive_duplicate_count"] == 1
    assert diagnostics["low_confidence_review_count"] == 2


def test_wer_cer_evaluation_is_reference_based():
    result = evaluate_transcript("gold buy now", "gold sell now")
    assert result["wer"] == 1 / 3
    assert result["cer"] > 0
    assert result["reference_required"] is True


def test_benchmark_reference_metrics_are_independent_of_asr_confidence():
    result = evaluate_reference("gold buy now", "gold sell now")
    assert result["wer"]["rate"] == 1 / 3
    assert result["cer"]["rate"] > 0
    assert result["reference_type"] == "user_supplied_human_reviewed_transcript"
