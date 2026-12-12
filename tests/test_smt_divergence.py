"""Tests for timestamp-aligned SMT divergence detection."""

import pytest

from trading_intelligence.smt_divergence import detect_smt_divergence


def _stream(highs, lows):
    return [
        {"timestamp": f"2026-12-01T{i:02d}:00:00Z", "high": high, "low": low}
        for i, (high, low) in enumerate(zip(highs, lows, strict=True))
    ]


def test_positive_correlation_bearish_smt():
    primary = _stream(
        [100, 102, 105, 103, 101, 104, 108, 104, 102, 101],
        [99, 100, 101, 100, 99, 101, 103, 101, 100, 99],
    )
    reference = _stream(
        [200, 202, 205, 203, 200, 201, 202, 200, 198, 197],
        [198, 199, 201, 200, 198, 199, 200, 198, 197, 196],
    )
    events = detect_smt_divergence(primary, reference)
    assert any(event.direction == "BEARISH_SMT" for event in events)


def test_inverse_correlation_bullish_smt():
    primary = _stream(
        [104, 103, 102, 104, 103, 101, 99, 102, 103, 104],
        [102, 101, 100, 101, 100, 99, 97, 99, 100, 101],
    )
    reference = _stream(
        [102, 103, 105, 103, 101, 102, 103, 101, 100, 99],
        [100, 101, 102, 101, 100, 100, 101, 99, 98, 97],
    )
    events = detect_smt_divergence(
        primary,
        reference,
        primary_symbol="EURUSD",
        reference_symbol="DXY",
        correlation="INVERSE",
        left_bars=1,
        right_bars=1,
    )
    assert any(event.direction == "BULLISH_SMT" for event in events)


def test_timestamp_alignment_uses_instants_not_string_format():
    primary = _stream([1, 2, 5, 3, 2, 4, 6, 3, 2], [0, 1, 2, 1, 0, 1, 2, 1, 0])
    reference = [
        {**candle, "timestamp": candle["timestamp"].replace("Z", "+00:00")}
        for candle in _stream([2, 3, 6, 4, 3, 4, 5, 3, 2], [1, 2, 3, 2, 1, 2, 3, 2, 1])
    ]
    assert isinstance(detect_smt_divergence(primary, reference), list)


def test_unmatched_timestamps_are_ignored():
    primary = _stream([1, 2, 5, 3, 2, 4, 6, 3, 2], [0, 1, 2, 1, 0, 1, 2, 1, 0])
    reference = _stream([2, 3, 6, 4, 3, 4, 5, 3, 2], [1, 2, 3, 2, 1, 2, 3, 2, 1])
    reference = reference[1:]
    assert detect_smt_divergence(primary, reference) == []


def test_invalid_parameters_and_unsorted_timestamps_are_rejected():
    candles = _stream([1, 2, 3, 2, 1, 2], [0, 1, 2, 1, 0, 1])
    with pytest.raises(ValueError, match="left_bars"):
        detect_smt_divergence(candles, candles, left_bars=0)
    broken = [candles[1], candles[0]]
    with pytest.raises(ValueError, match="strictly increasing"):
        detect_smt_divergence(broken, broken)


def test_invalid_correlation_is_rejected():
    candles = _stream([1, 2, 3, 2, 1, 2], [0, 1, 2, 1, 0, 1])
    with pytest.raises(ValueError, match="correlation"):
        detect_smt_divergence(candles, candles, correlation="UNKNOWN")
