"""Unit tests for IFVG and BPR detection."""

import pytest

from trading_intelligence.ifvg_and_bpr import (
    FVGZone,
    detect_balanced_price_ranges,
    detect_fvgs,
    detect_inversion_fvgs,
)


def test_bearish_ifvg_and_bpr() -> None:
    candles = [
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 101, "high": 105, "low": 101, "close": 104.5},
        {"open": 104.5, "high": 106, "low": 104, "close": 105},
        {"open": 105, "high": 105, "low": 103.5, "close": 103.5},
        {"open": 103.5, "high": 103.8, "low": 100, "close": 100.5},
        {"open": 100.5, "high": 102.5, "low": 99, "close": 99.5},
    ]
    fvgs = detect_fvgs(candles, min_gap_size=0.5)
    assert len(fvgs) == 2

    ifvgs = detect_inversion_fvgs(candles, fvgs)
    assert len(ifvgs) == 1
    assert ifvgs[0].flipped_polarity == "BEARISH_IFVG"
    assert ifvgs[0].inversion_index == 4
    assert ifvgs[0].retested is True
    assert ifvgs[0].retest_index == 5

    bprs = detect_balanced_price_ranges(fvgs)
    assert len(bprs) == 1
    assert bprs[0].overlap_low == 102.5
    assert bprs[0].overlap_high == 103.5
    assert bprs[0].dominant_bias == "BEARISH"


def test_bullish_ifvg_from_bearish_fvg() -> None:
    candles = [
        {"open": 106, "high": 108, "low": 105, "close": 107},
        {"open": 107, "high": 107, "low": 102, "close": 103},
        {"open": 103, "high": 104, "low": 101, "close": 102},
        {"open": 102, "high": 106, "low": 101, "close": 105.5},
        {"open": 105, "high": 109, "low": 104, "close": 108},
    ]
    zones = [FVGZone(2, "BEARISH_FVG", 104.0, 105.0)]
    events = detect_inversion_fvgs(candles, zones)
    assert len(events) == 1
    assert events[0].flipped_polarity == "BULLISH_IFVG"
    assert events[0].inversion_index == 3


def test_wick_beyond_fvg_without_close_does_not_invert() -> None:
    candles = [
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 101, "high": 105, "low": 101, "close": 104.5},
        {"open": 104.5, "high": 106, "low": 104, "close": 105},
        {"open": 103, "high": 104, "low": 100, "close": 102.5},
    ]
    zones = [FVGZone(2, "BULLISH_FVG", 102.0, 104.0)]
    assert detect_inversion_fvgs(candles, zones) == []


def test_bpr_uses_later_fvg_for_dominant_bias() -> None:
    zones = [
        FVGZone(2, "BULLISH_FVG", 100, 105),
        FVGZone(5, "BEARISH_FVG", 102, 108),
    ]
    result = detect_balanced_price_ranges(zones)
    assert len(result) == 1
    assert result[0].overlap_low == 102
    assert result[0].overlap_high == 105
    assert result[0].dominant_bias == "BEARISH"


def test_touching_fvg_edges_do_not_form_bpr() -> None:
    zones = [
        FVGZone(2, "BULLISH_FVG", 100, 102),
        FVGZone(5, "BEARISH_FVG", 102, 104),
    ]
    assert detect_balanced_price_ranges(zones) == []


def test_detect_fvgs_respects_minimum_gap_and_middle_candle_direction() -> None:
    candles = [
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 101, "high": 105, "low": 101, "close": 104},
        {"open": 104, "high": 106, "low": 104, "close": 105},
    ]
    assert detect_fvgs(candles, min_gap_size=2.1) == []
    assert detect_fvgs(candles, min_gap_size=1.9) == [
        FVGZone(2, "BULLISH_FVG", 102.0, 104.0)
    ]


@pytest.mark.parametrize(
    "zone",
    [
        FVGZone(-1, "BULLISH_FVG", 1, 2),
        FVGZone(0, "BULLISH_FVG", 2, 1),
    ],
)
def test_rejects_invalid_fvg_zone(zone: FVGZone) -> None:
    candles = [{"open": 1, "high": 3, "low": 0, "close": 2}]
    with pytest.raises(ValueError):
        detect_inversion_fvgs(candles, [zone])


def test_rejects_non_finite_candle_values() -> None:
    candles = [{"open": 1, "high": float("inf"), "low": 0, "close": 2}]
    with pytest.raises(ValueError, match="finite"):
        detect_fvgs(candles)
