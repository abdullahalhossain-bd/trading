import pytest

from trading_intelligence.market_structure import analyze_market_structure


def _candles(highs, lows):
    return [
        {
            "timestamp": f"2026-01-01T00:{index:02d}:00Z",
            "open": (high + low) / 2,
            "high": high,
            "low": low,
            "close": (high + low) / 2,
        }
        for index, (high, low) in enumerate(zip(highs, lows, strict=True))
    ]


def test_confirmed_fractal_pivots_have_later_confirmation_timestamp():
    candles = _candles(
        [10, 12, 11, 13, 12, 14, 13, 12, 11],
        [5, 6, 4, 7, 5, 8, 6, 7, 8],
    )
    result = analyze_market_structure(candles, left_bars=1, right_bars=1)
    highs = [pivot for pivot in result["pivots"] if pivot["pivot_type"] == "high"]
    lows = [pivot for pivot in result["pivots"] if pivot["pivot_type"] == "low"]

    assert [pivot["label"] for pivot in highs] == ["initial_high", "HH", "HH"]
    assert [pivot["label"] for pivot in lows] == ["initial_low", "HL", "HL"]
    assert highs[0]["pivot_index"] == 1
    assert highs[0]["confirmed_at_index"] == 2
    assert highs[0]["confirmation_timestamp"] == candles[2]["timestamp"]
    assert result["summary"]["structure_bias"] == "bullish_structure"


def test_market_structure_classifies_lower_high_and_lower_low():
    candles = _candles(
        [10, 14, 12, 13, 11, 12, 10, 11, 9],
        [5, 7, 4, 6, 3, 5, 2, 4, 1],
    )
    result = analyze_market_structure(candles, left_bars=1, right_bars=1)
    highs = [pivot["label"] for pivot in result["pivots"] if pivot["pivot_type"] == "high"]
    lows = [pivot["label"] for pivot in result["pivots"] if pivot["pivot_type"] == "low"]

    assert "LH" in highs
    assert "LL" in lows
    assert result["summary"]["structure_bias"] == "bearish_structure"


def test_equal_high_and_low_use_explicit_price_tolerance():
    candles = _candles(
        [10, 12, 11, 12.05, 11, 13, 12],
        [5, 6, 4, 5, 4.05, 6, 5],
    )
    result = analyze_market_structure(candles, left_bars=1, right_bars=1, equal_tolerance_price=0.1)
    labels = {pivot["label"] for pivot in result["pivots"]}
    assert "EH" in labels
    assert "EL" in labels


def test_market_structure_rejects_unsorted_timestamps():
    candles = _candles([10, 12, 11], [5, 6, 4])
    candles[2]["timestamp"] = candles[0]["timestamp"]
    with pytest.raises(ValueError, match="strictly increasing"):
        analyze_market_structure(candles, left_bars=1, right_bars=1)


def test_market_structure_rejects_invalid_ohlc():
    candles = _candles([10, 12, 11], [5, 6, 4])
    candles[1]["high"] = 1
    with pytest.raises(ValueError, match="inconsistent"):
        analyze_market_structure(candles, left_bars=1, right_bars=1)


def test_market_structure_rejects_insufficient_history():
    with pytest.raises(ValueError, match="Not enough candles"):
        analyze_market_structure(_candles([10, 12], [5, 6]), left_bars=1, right_bars=1)


def test_bos_and_choch_only_trigger_after_pivot_confirmation():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 8, "high": 10, "low": 6, "close": 8},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 10, "high": 12, "low": 7, "close": 11},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 8, "high": 11, "low": 5, "close": 8},
        {"timestamp": "2026-01-01T00:03:00Z", "open": 12, "high": 14, "low": 8, "close": 13},
        {"timestamp": "2026-01-01T00:04:00Z", "open": 6, "high": 13, "low": 4, "close": 4.5},
    ]
    result = analyze_market_structure(candles, left_bars=1, right_bars=1)

    assert [(event["event_type"], event["direction"]) for event in result["structure_breaks"]] == [
        ("BOS", "bullish"),
        ("CHoCH", "bearish"),
    ]
    first, second = result["structure_breaks"]
    assert first["break_index"] == 3
    assert first["pivot_confirmation_index"] == 2
    assert first["bars_after_pivot_confirmation"] == 1
    assert first["break_basis"] == "candle_close"
    assert second["break_index"] == 4
    assert second["broken_level"] == 5


def test_structure_breaks_do_not_reuse_a_broken_pivot():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 8, "high": 10, "low": 6, "close": 8},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 10, "high": 12, "low": 7, "close": 11},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 8, "high": 11, "low": 5, "close": 8},
        {"timestamp": "2026-01-01T00:03:00Z", "open": 12, "high": 14, "low": 8, "close": 13},
        {"timestamp": "2026-01-01T00:04:00Z", "open": 12, "high": 13, "low": 9, "close": 12},
    ]
    result = analyze_market_structure(candles, left_bars=1, right_bars=1)
    bullish_events = [
        event for event in result["structure_breaks"]
        if event["direction"] == "bullish"
    ]
    assert len(bullish_events) == 1


def test_same_candle_break_of_both_active_levels_is_ambiguous():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 8, "high": 10, "low": 6, "close": 8},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 10, "high": 12, "low": 7, "close": 11},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 8, "high": 11, "low": 5, "close": 8},
        {"timestamp": "2026-01-01T00:03:00Z", "open": 8, "high": 14, "low": 3, "close": 4},
    ]
    result = analyze_market_structure(candles, left_bars=1, right_bars=1)
    assert result["structure_breaks"][-1]["event_type"] == "ambiguous_dual_structure_break"
    assert result["structure_breaks"][-1]["direction"] == "ambiguous"
