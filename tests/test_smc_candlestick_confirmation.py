import pytest

from trading_intelligence.candlestick import (
    Candle,
    detect_displacement,
    detect_engulfing,
    detect_inside_bar_compression,
    detect_sweep_rejection,
    evaluate_candlestick_confirmations,
)


def c(i, o, h, low, close):
    return Candle(f"2026-12-13T{i:02d}:00:00Z", o, h, low, close)


def test_sweep_rejection_reclaims_liquidity():
    signal = detect_sweep_rejection(c(0, 100.2, 100.8, 98.8, 100.6), 0, liquidity_level=100)
    assert signal and signal.direction == "BULLISH" and signal.level_reclaimed
    assert detect_sweep_rejection(c(1, 99.5, 99.9, 98.5, 99.7), 1, liquidity_level=100) is None


def test_displacement_requires_body_and_atr_expansion():
    signal = detect_displacement(c(0, 100, 103, 100, 102.5), 0, atr=1.5)
    assert signal and signal.direction == "BULLISH"
    assert signal.body_ratio >= 0.70 and signal.atr_multiple >= 1.5
    assert detect_displacement(c(1, 100, 101, 99.8, 100.5), 1, atr=1.5) is None


def test_engulfing_requires_poi_intersection():
    prev, curr = c(0, 101, 101.2, 100.2, 100.4), c(1, 100.3, 101.5, 100.2, 101.3)
    signal = detect_engulfing(prev, curr, 1, poi_zone=(100, 100.6))
    assert signal and signal.direction == "BULLISH"
    assert detect_engulfing(prev, curr, 1, poi_zone=(95, 96)) is None


def test_inside_bar_compression_cluster():
    candles = [
        c(0, 100, 104, 99, 103),
        c(1, 101, 102, 100.8, 101.5),
        c(2, 101.2, 101.8, 101, 101.4),
    ]
    signal = detect_inside_bar_compression(candles, 2, atr=2, min_inside_bars=2)
    assert signal and signal.inside_bar_count == 2
    assert (signal.range_high, signal.range_low) == (104, 99)


def test_unified_engine_and_index_validation():
    candles = [c(i, 100.5, 101.5, 100, 100.8) for i in range(10)]
    candles.extend([c(10, 100.8, 101, 99.9, 100.1), c(11, 100, 103.6, 99.9, 103.3)])
    result = evaluate_candlestick_confirmations(candles, 11, poi_zone=(99.8, 100.5))
    assert result.bias == "BULLISH"
    assert result.engulfing and result.displacement
    assert result.confidence_score >= 0.55
    with pytest.raises(ValueError):
        evaluate_candlestick_confirmations(candles, 99)


def test_mss_filter_requires_matching_directional_displacement():
    from trading_intelligence.candlestick import confirm_mss_with_candlestick_displacement

    candles = [c(i, 100, 100.5, 99.5, 100.1) for i in range(10)]
    candles.append(c(10, 100, 103, 99.9, 102.8))
    event = {"index": 10, "direction": "BULLISH_MSS", "tier": "MINOR_MSS"}
    result = confirm_mss_with_candlestick_displacement(candles, event)
    assert result["candlestick_displacement_confirmed"] is True
    assert result["candlestick_filter_status"] == "confirmed"
    assert result["direction"] == "BULLISH_MSS"


def test_mss_filter_rejects_opposite_direction():
    from trading_intelligence.candlestick import confirm_mss_with_candlestick_displacement

    candles = [c(i, 100, 100.5, 99.5, 100.1) for i in range(10)]
    candles.append(c(10, 103, 103.1, 100, 100.2))
    event = {"index": 10, "direction": "BULLISH_MSS"}
    result = confirm_mss_with_candlestick_displacement(candles, event)
    assert result["candlestick_displacement_confirmed"] is False
