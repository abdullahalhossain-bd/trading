from trading_intelligence.market_structure_mss import detect_major_minor_mss


def _mss_candles():
    values = [
        (8, 9, 7, 8),
        (10, 12, 8, 11),
        (8, 10, 5, 7),
        (7, 9, 6, 6),
        (5, 8, 4, 4),
        (7, 11, 6, 8),
        (8, 10, 7, 9),
        (9, 14, 8, 13),
    ]
    return [
        {
            "timestamp": f"2026-01-01T00:{index:02d}:00Z",
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
        }
        for index, (open_, high, low, close) in enumerate(values)
    ]


def test_major_and_minor_mss_are_reported_separately():
    result = detect_major_minor_mss(
        _mss_candles(),
        major_left=1,
        major_right=1,
        minor_left=1,
        minor_right=1,
        min_displacement=1.0,
    )

    assert result["summary"]["major_mss_count"] >= 1
    assert result["summary"]["minor_mss_count"] >= 1
    assert all(event["tier"] in {"MAJOR_MSS", "MINOR_MSS"} for event in result["events"])
    assert all(event["direction"] == "BULLISH_MSS" for event in result["events"])


def test_mss_pivot_is_only_available_after_confirmation():
    result = detect_major_minor_mss(
        _mss_candles(),
        major_left=1,
        major_right=1,
        minor_left=1,
        minor_right=1,
        min_displacement=0.0,
    )

    for event in result["events"]:
        assert event["pivot_confirmation_index"] > event["pivot_index"]
        assert event["pivot_confirmation_index"] <= event["index"]
        assert event["pivot_confirmation_timestamp"] <= event["timestamp"]


def test_mss_validation_rejects_invalid_parameters():
    try:
        detect_major_minor_mss(_mss_candles(), major_left=0)
    except ValueError as exc:
        assert "major_left" in str(exc)
    else:
        raise AssertionError("Expected invalid major_left to be rejected")


def test_mss_does_not_mutate_input_candles():
    candles = _mss_candles()
    before = [dict(item) for item in candles]

    detect_major_minor_mss(
        candles,
        major_left=1,
        major_right=1,
        minor_left=1,
        minor_right=1,
    )

    assert candles == before
