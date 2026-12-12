"""Unit tests for New York time-based liquidity levels."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from trading_intelligence.time_based_liquidity import (
    classify_killzone,
    detect_time_based_liquidity,
)


def _candle(timestamp, high, low, close):
    return {"timestamp": timestamp, "high": high, "low": low, "close": close}


def test_killzone_classification_uses_new_york_time_and_dst():
    assert classify_killzone("2026-12-07T02:00:00Z") == "ASIAN_RANGE"
    assert classify_killzone("2026-12-07T08:00:00Z") == "LONDON_KZ"
    assert classify_killzone("2026-12-07T13:30:00Z") == "NY_AM_KZ"
    assert classify_killzone("2026-12-07T15:00:00Z") == "LONDON_CLOSE_KZ"
    # 08:30 New York is UTC-5 in winter and UTC-4 in summer.
    assert classify_killzone("2026-07-07T12:30:00Z") == "NY_AM_KZ"


def test_asian_pdh_and_pwh_sweeps():
    candles = [
        _candle("2026-12-04T02:00:00Z", 2650.0, 2640.0, 2645.0),
        _candle("2026-12-04T14:00:00Z", 2655.0, 2638.0, 2648.0),
        _candle("2026-12-07T08:00:00Z", 2657.0, 2646.0, 2652.0),
    ]
    result = detect_time_based_liquidity(candles)
    pools = {(pool["pool_type"], pool["period_label"]): pool for pool in result["pools"]}

    # 02:00 UTC on Dec 4 is 21:00 EST on Dec 3; evening range labels Dec 4.
    assert pools[("ASIAN_HIGH", "2026-12-04")]["price"] == 2650.0
    pdh = pools[("PDH", "2026-12-04")]
    assert pdh["price"] == 2655.0
    assert pdh["swept"] is True
    assert pdh["sweep_type"] == "WICK_SWEEP"
    pwh = pools[("PWH", "2026-W49")]
    assert pwh["price"] == 2655.0
    assert pwh["swept"] is True
    assert pwh["sweep_type"] == "WICK_SWEEP"


def test_body_break_and_unswept_levels():
    candles = [
        _candle("2026-12-01T15:00:00Z", 110, 90, 100),
        _candle("2026-12-02T15:00:00Z", 111, 91, 110),
        _candle("2026-12-03T15:00:00Z", 112, 92, 111),
    ]
    result = detect_time_based_liquidity(candles)
    pools = {(pool["pool_type"], pool["period_label"]): pool for pool in result["pools"]}
    assert pools[("PDH", "2026-12-01")]["sweep_type"] == "BODY_BREAK"
    assert pools[("PDL", "2026-12-01")]["sweep_type"] == "UNSWEPT"


def test_empty_input_returns_empty_result():
    assert detect_time_based_liquidity([]) == {"killzone_tags": [], "pools": []}


def test_naive_timestamp_is_treated_as_utc():
    assert classify_killzone("2026-12-07T13:30:00") == "NY_AM_KZ"


def test_rejects_unsorted_or_duplicate_timestamps():
    candles = [
        _candle("2026-12-01T15:00:00Z", 110, 90, 100),
        _candle("2026-12-01T15:00:00Z", 111, 91, 110),
    ]
    with pytest.raises(ValueError, match="strictly increasing"):
        detect_time_based_liquidity(candles)


@pytest.mark.parametrize(
    "candle",
    [
        _candle("2026-12-01T15:00:00Z", float("inf"), 90, 100),
        _candle("2026-12-01T15:00:00Z", 90, 100, 95),
    ],
)
def test_rejects_non_finite_or_inconsistent_ohlc(candle):
    with pytest.raises(ValueError):
        detect_time_based_liquidity([candle])


def test_invalid_timestamp_is_rejected():
    with pytest.raises(ValueError, match="ISO-8601"):
        classify_killzone("not-a-timestamp")
