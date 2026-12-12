from trading_intelligence.market_structure_ibos import detect_internal_bos


def _candles():
    values = [
        (7, 8, 6, 7),
        (8, 10, 7, 9),
        (9, 11, 8, 10),
        (10, 15, 9, 10),
        (9, 12, 7, 8),
        (8, 10, 6, 7),
        (7, 8, 3, 6),
        (8, 9, 5, 8),
        (9, 11, 7, 10),
        (10, 13, 8, 11),
        (9, 11, 7, 8),
        (8, 10, 6, 7),
        (12, 14.5, 9, 14),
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


def test_detects_bullish_internal_bos_inside_external_range():
    result = detect_internal_bos(
        _candles(),
        external_left=2,
        external_right=2,
        internal_left=1,
        internal_right=1,
    )

    bullish = [event for event in result["events"] if event["direction"] == "BULLISH_IBOS"]
    assert bullish
    event = bullish[0]
    assert event["external_low"] < event["break_close"] < event["external_high"]
    assert event["pivot_confirmation_index"] <= event["index"]
    assert event["break_basis"] == "candle_close"


def test_ibos_reports_confirmation_and_does_not_mutate_candles():
    candles = _candles()
    before = [dict(candle) for candle in candles]
    result = detect_internal_bos(
        candles,
        external_left=2,
        external_right=2,
        internal_left=1,
        internal_right=1,
    )

    assert result["lookahead_used"] is False
    assert candles == before
    assert all(
        event["pivot_confirmation_index"] <= event["index"]
        for event in result["events"]
    )


def test_ibos_rejects_invalid_parameters_and_ohlc():
    try:
        detect_internal_bos(_candles(), internal_right=0)
    except ValueError as exc:
        assert "internal_right" in str(exc)
    else:
        raise AssertionError("Expected invalid internal_right to be rejected")

    candles = _candles()
    candles[0]["low"] = 100
    try:
        detect_internal_bos(candles)
    except ValueError as exc:
        assert "inconsistent OHLC" in str(exc)
    else:
        raise AssertionError("Expected inconsistent OHLC to be rejected")
