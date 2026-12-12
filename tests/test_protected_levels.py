from trading_intelligence.protected_levels import analyze_protected_levels


def _candles():
    values = [
        (5, 8, 4, 6),
        (6, 10, 5, 8),
        (8, 9, 5, 7),
        (7, 11, 7, 10),
        (10, 12, 8, 11),
        (11, 11, 6, 7),
        (7, 8, 4, 4),
        (4, 7, 3, 5),
        (5, 9, 4, 8),
        (8, 13, 7, 13),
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


def test_detects_bos_then_protected_low_and_bearish_shift():
    result = analyze_protected_levels(_candles(), left_bars=1, right_bars=1)

    assert result["bos_events"]
    bullish_bos = next(
        event for event in result["bos_events"] if event["direction"] == "BULLISH_BOS"
    )
    assert bullish_bos["index"] == 3
    assert bullish_bos["new_protected_low"] == 5

    bearish_shift = next(
        event
        for event in result["trend_shifts"]
        if event["direction"] == "BEARISH_SHIFT"
    )
    assert bearish_shift["index"] == 6
    assert bearish_shift["broken_protected_price"] == 5
    assert result["current_trend"] == "BULLISH" or result["current_trend"] == "BEARISH"


def test_protected_high_can_confirm_bullish_shift():
    result = analyze_protected_levels(_candles(), left_bars=1, right_bars=1)

    bullish_shift = next(
        event for event in result["trend_shifts"]
        if event["direction"] == "BULLISH_SHIFT"
    )
    assert bullish_shift["index"] == 9
    assert bullish_shift["broken_protected_price"] == 12


def test_reports_causal_metadata_and_does_not_mutate_input():
    candles = _candles()
    before = [dict(candle) for candle in candles]
    result = analyze_protected_levels(candles, left_bars=1, right_bars=1)

    assert result["lookahead_used"] is False
    assert result["schema_version"] == "protected_levels_v1"
    assert candles == before


def test_rejects_invalid_parameters_and_non_finite_ohlc():
    candles = _candles()
    try:
        analyze_protected_levels(candles, left_bars=0)
    except ValueError as exc:
        assert "at least 1" in str(exc)
    else:
        raise AssertionError("Expected invalid pivot parameters to be rejected")

    candles[0]["close"] = float("nan")
    try:
        analyze_protected_levels(candles, left_bars=1, right_bars=1)
    except ValueError as exc:
        assert "non-finite" in str(exc)
    else:
        raise AssertionError("Expected non-finite OHLC to be rejected")
