"""Unit tests for the Power of Three (AMD) detector."""

import pytest

from trading_intelligence.power_of_three_amd import detect_po3_amd


def test_bullish_po3_amd() -> None:
    candles = [
        {"open": 100.0, "high": 100.4, "low": 99.6, "close": 100.1},
        {"open": 100.1, "high": 100.5, "low": 99.5, "close": 99.9},
        {"open": 99.9, "high": 100.3, "low": 99.7, "close": 100.0},
        {"open": 100.0, "high": 100.4, "low": 99.6, "close": 100.2},
        {"open": 100.2, "high": 100.2, "low": 98.8, "close": 99.8},
        {"open": 99.8, "high": 101.8, "low": 99.7, "close": 101.5},
    ]
    events = detect_po3_amd(candles, accum_bars=4, max_accum_range_pct=0.02)
    assert len(events) == 1
    event = events[0]
    assert event.direction == "BULLISH_PO3"
    assert event.accum_low == 99.5
    assert event.accum_high == 100.5
    assert event.manipulation_index == 4
    assert event.manipulation_extreme == 98.8
    assert event.distribution_index == 5
    assert event.distribution_close == 101.5


def test_bearish_po3_amd() -> None:
    candles = [
        {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.1},
        {"open": 100.1, "high": 100.4, "low": 99.6, "close": 99.9},
        {"open": 99.9, "high": 100.3, "low": 99.7, "close": 100.0},
        {"open": 100.0, "high": 100.4, "low": 99.6, "close": 99.8},
        {"open": 99.8, "high": 101.2, "low": 99.8, "close": 100.2},
        {"open": 100.2, "high": 100.3, "low": 98.4, "close": 98.6},
    ]
    events = detect_po3_amd(candles, accum_bars=4, max_accum_range_pct=0.02)
    assert len(events) == 1
    assert events[0].direction == "BEARISH_PO3"
    assert events[0].manipulation_extreme == 101.2


def test_sweep_without_rejection_is_not_manipulation() -> None:
    candles = [
        {"high": 100.4, "low": 99.6, "close": 100.0},
        {"high": 100.5, "low": 99.5, "close": 100.0},
        {"high": 100.3, "low": 99.7, "close": 100.0},
        {"high": 100.4, "low": 99.6, "close": 100.0},
        {"high": 100.2, "low": 98.8, "close": 98.9},
        {"high": 101.8, "low": 99.7, "close": 101.5},
    ]
    assert detect_po3_amd(candles, accum_bars=4, max_accum_range_pct=0.02) == []


def test_both_sides_swept_in_one_candle_is_ambiguous() -> None:
    candles = [
        {"high": 100.4, "low": 99.6, "close": 100.0},
        {"high": 100.5, "low": 99.5, "close": 100.0},
        {"high": 100.3, "low": 99.7, "close": 100.0},
        {"high": 100.4, "low": 99.6, "close": 100.0},
        {"high": 101.0, "low": 99.0, "close": 100.0},
        {"high": 101.8, "low": 99.7, "close": 101.5},
    ]
    assert detect_po3_amd(candles, accum_bars=4, max_accum_range_pct=0.02) == []


def test_distribution_must_follow_manipulation_and_be_within_lookahead() -> None:
    candles = [
        {"high": 100.4, "low": 99.6, "close": 100.0},
        {"high": 100.5, "low": 99.5, "close": 100.0},
        {"high": 100.3, "low": 99.7, "close": 100.0},
        {"high": 100.4, "low": 99.6, "close": 100.0},
        {"high": 100.2, "low": 98.8, "close": 99.8},
        {"high": 101.8, "low": 99.7, "close": 101.5},
    ]
    assert (
        detect_po3_amd(
            candles, accum_bars=4, max_accum_range_pct=0.02, max_lookahead_bars=1
        )
        == []
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"accum_bars": 1}, "accum_bars"),
        ({"max_lookahead_bars": 0}, "max_lookahead_bars"),
        ({"max_accum_range_pct": -0.1}, "max_accum_range_pct"),
        ({"max_accum_range_pct": float("nan")}, "max_accum_range_pct"),
    ],
)
def test_invalid_parameters(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        detect_po3_amd([], **kwargs)


def test_invalid_ohlc_is_rejected() -> None:
    candles = [{"high": 99.0, "low": 100.0, "close": 100.0}]
    with pytest.raises(ValueError, match="inconsistent OHLC"):
        detect_po3_amd(candles)
