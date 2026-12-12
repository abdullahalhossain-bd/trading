from trading_intelligence.inducement_detector import detect_inducement


def _candles():
    values = [
        (5, 7, 4, 6),
        (6, 10, 5, 9),
        (9, 9, 6, 7),
        (7, 9, 5, 8),
        (8, 12, 7, 11),
        (11, 11, 9, 10),
        (10, 10, 8, 9),
        (9, 11, 9, 10),
        (10, 10, 7, 9),
    ]
    return [
        {
            "timestamp": f"2026-02-01T00:{index:02d}:00Z",
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
        }
        for index, (open_, high, low, close) in enumerate(values)
    ]


def test_detects_first_bullish_idm_and_wick_sweep():
    result = detect_inducement(
        _candles(), swing_left=1, swing_right=1, internal_left=1, internal_right=1
    )

    assert result["events"]
    event = result["events"][0]
    assert event["kind"] == "BULLISH_IDM"
    assert event["bos_index"] == 4
    assert event["pivot_index"] == 6
    assert event["price"] == 8
    assert event["swept"] is True
    assert event["sweep_index"] == 8
    assert event["sweep_type"] == "WICK_SWEEP"


def test_idm_pivot_must_be_after_bos_and_inside_protected_range():
    result = detect_inducement(
        _candles(), swing_left=1, swing_right=1, internal_left=1, internal_right=1
    )

    for event in result["events"]:
        assert event["pivot_index"] > event["bos_index"]
        if event["kind"] == "BULLISH_IDM":
            assert event["price"] > event["protected_level"]
        else:
            assert event["price"] < event["protected_level"]


def test_reports_confirmation_and_no_lookahead_metadata():
    result = detect_inducement(
        _candles(), swing_left=1, swing_right=1, internal_left=1, internal_right=1
    )

    assert result["schema_version"] == "smc_inducement_v1"
    assert result["lookahead_used"] is False
    assert result["candidate_count"] == len(result["events"])
    confirmed = [
        event["confirmation_index"] >= event["pivot_index"] + 1
        for event in result["events"]
    ]
    assert all(confirmed)


def test_rejects_invalid_pivot_parameters():
    try:
        detect_inducement(_candles(), internal_left=0)
    except ValueError as exc:
        assert "at least 1" in str(exc)
    else:
        raise AssertionError("Expected invalid pivot parameters to be rejected")
