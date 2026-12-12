from trading_intelligence.video.pattern_detector_runtime import evaluate_pattern_rules


def test_pattern_detector_returns_match_when_all_rules_pass() -> None:
    result = evaluate_pattern_rules(
        pattern_id="I-BOS",
        pattern_version=1,
        required_features=["close_price", "swing_high", "confirmation.close_above"],
        rules=[
            {"feature": "close_price", "operator": "gt", "value": 100.0},
            {"feature": "swing_high", "operator": "eq", "value": 100.0},
            {"feature": "confirmation.close_above", "operator": "eq", "value": True},
        ],
        features={
            "close_price": 101.2,
            "swing_high": 100.0,
            "confirmation": {"close_above": True},
        },
    )

    assert result["status"] == "match"
    assert result["matched"] is True
    assert result["mismatch_reasons"] == []
    assert result["execution_authorized"] is False


def test_pattern_detector_returns_all_mismatch_reasons() -> None:
    result = evaluate_pattern_rules(
        pattern_id="I-BOS",
        pattern_version=2,
        required_features=["close_price", "swing_high", "candle_close_confirmed"],
        rules=[
            {"feature": "close_price", "operator": "gt", "value": 100.0},
            {"feature": "swing_high", "operator": "eq", "value": 100.0},
        ],
        features={"close_price": 99.0, "swing_high": 101.0},
    )

    assert result["status"] == "no_match"
    assert result["matched"] is False
    assert [item["code"] for item in result["mismatch_reasons"]] == [
        "REQUIRED_FEATURE_MISSING",
        "RULE_NOT_SATISFIED",
        "RULE_NOT_SATISFIED",
    ]


def test_pattern_detector_distinguishes_no_match_from_missing_evidence() -> None:
    result = evaluate_pattern_rules(
        pattern_id="I-BOS",
        pattern_version=1,
        required_features=["close_price"],
        rules=[{"feature": "close_price", "operator": "between", "value": [100, 105]}],
        features={"close_price": 110},
    )

    assert result["status"] == "no_match"
    assert result["mismatch_reasons"][0]["code"] == "RULE_NOT_SATISFIED"


def test_pattern_detector_rejects_unsafe_or_malformed_rule_types() -> None:
    result = evaluate_pattern_rules(
        pattern_id="I-BOS",
        pattern_version=1,
        required_features=["close_price"],
        rules=[{"feature": "close_price", "operator": ["exec"], "value": 100}],
        features={"close_price": 101},
    )

    assert result["status"] == "unknown"
    assert result["mismatch_reasons"][0]["code"] == "UNSUPPORTED_OPERATOR"


def test_pattern_detector_requires_a_json_object_for_features() -> None:
    result = evaluate_pattern_rules(
        pattern_id="I-BOS",
        pattern_version=1,
        required_features=[],
        rules=[],
        features=[],  # type: ignore[arg-type]
    )

    assert result["status"] == "unknown"
    assert result["mismatch_reasons"][0]["code"] == "FEATURE_BUNDLE_INVALID"
