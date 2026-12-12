from trading_intelligence.learning.definition_learning import (
    calculate_validation_metrics,
    extract_definition_observations,
)


def test_bare_bos_mention_is_not_learned_as_a_definition():
    result = extract_definition_observations(
        [{"start_ms": 1000, "end_ms": 1400, "text": "We will discuss BOS today."}],
        video_id=7,
    )

    assert result["concepts"] == {}
    assert result["ignored_bare_mentions"] == 1


def test_bos_definition_extracts_swing_close_timeframe_and_context():
    result = extract_definition_observations(
        [
            {
                "start_ms": 1000,
                "end_ms": 3500,
                "text": "Bullish BOS happens when a candle closes above the previous swing high on H1.",
            }
        ],
        video_id=7,
    )

    evidence = result["concepts"]["bos"][0]
    assert evidence["label"] == "definition"
    assert evidence["dimensions"]["break_basis"] == "candle_close"
    assert evidence["dimensions"]["break_direction"] == "upward"
    assert evidence["dimensions"]["swing_reference"] == "previous swing high"
    assert evidence["dimensions"]["timeframe"] == ["H1"]
    assert evidence["dimensions"]["trend_context"] == ["bullish"]


def test_wick_rejection_until_close_teaches_candle_close_rule():
    result = extract_definition_observations(
        [
            {
                "start_ms": 5000,
                "end_ms": 7000,
                "text": "A wick above the swing high is not BOS unless the candle closes above it.",
            }
        ],
        video_id=9,
    )

    evidence = result["concepts"]["bos"][0]
    assert evidence["label"] == "negative_example"
    assert evidence["dimensions"]["break_basis"] == "candle_close"
    assert evidence["exceptions"] == []


def test_explicit_range_exclusion_is_preserved_as_definition_exception():
    result = extract_definition_observations(
        [
            {
                "start_ms": 8000,
                "end_ms": 10000,
                "text": "BOS is not valid in a ranging market even if price wicks above the previous swing high.",
            }
        ],
        video_id=10,
    )

    evidence = result["concepts"]["bos"][0]
    assert evidence["label"] == "negative_example"
    assert evidence["exceptions"]
    assert "trend_context" not in evidence["dimensions"]


def test_conflicting_bos_break_directions_are_marked_ambiguous():
    result = extract_definition_observations(
        [
            {
                "start_ms": 11000,
                "end_ms": 13000,
                "text": "BOS can occur when price breaks above a swing high or below a swing low.",
            }
        ],
        video_id=14,
    )

    evidence = result["concepts"]["bos"][0]
    assert evidence["dimensions"]["break_direction"] == "ambiguous"


def test_validation_metrics_require_positive_and_negative_held_out_examples():
    examples = [
        {"detected": True, "ground_truth": True, "sample_id": f"p{i}"} for i in range(15)
    ] + [{"detected": False, "ground_truth": False, "sample_id": f"n{i}"} for i in range(15)]
    result = calculate_validation_metrics(examples)

    assert result["status"] == "passed"
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["specificity"] == 1.0


def test_validation_does_not_pass_on_small_or_one_sided_dataset():
    result = calculate_validation_metrics(
        [{"detected": True, "ground_truth": True, "sample_id": "one"}]
    )

    assert result["status"] == "insufficient_data"
    assert result["sample_count"] == 1


def test_definition_extraction_joins_adjacent_asr_segments():
    result = extract_definition_observations(
        [
            {"start_ms": 1000, "end_ms": 1500, "text": "This is what I call BOS."},
            {
                "start_ms": 1500,
                "end_ms": 3000,
                "text": "It happens when price closes above the previous swing high.",
            },
        ],
        video_id=12,
    )

    evidence = result["concepts"]["bos"][0]
    assert evidence["start_ms"] == 1000
    assert evidence["end_ms"] == 3000
    assert "closes above the previous swing high" in evidence["quote"]


def test_definition_extraction_does_not_join_distant_unrelated_segments():
    result = extract_definition_observations(
        [
            {"start_ms": 1000, "end_ms": 1500, "text": "This is what I call BOS."},
            {
                "start_ms": 12000,
                "end_ms": 14000,
                "text": "The candle closes above the previous swing high.",
            },
        ],
        video_id=13,
    )

    assert result["concepts"] == {}
    assert result["ignored_bare_mentions"] == 1
