from datetime import UTC, datetime, timedelta

import pytest

from trading_intelligence.market_data.reliability import (
    compare_candles,
    freshness_state,
    map_video_time,
    recoverable_ranges,
    validate_candles,
)


def candle(stamp, price=100.0):
    return {
        "timestamp": stamp.isoformat(),
        "open": price,
        "high": price + 2,
        "low": price - 2,
        "close": price + 1,
    }


def test_validation_detects_missing_and_duplicate_candles():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = [
        candle(start),
        candle(start + timedelta(minutes=1)),
        candle(start + timedelta(minutes=3)),
    ]
    rows.append(rows[1])
    report = validate_candles(rows, timeframe="M1", requested_count=4)
    assert report["duplicate_timestamps"] == [(start + timedelta(minutes=1)).isoformat()]
    assert report["missing_candle_count"] == 1
    assert report["coverage_ratio"] == 0.75


def test_weekend_or_session_closure_can_be_excluded_by_calendar():
    friday = datetime(2026, 1, 2, 21, 59, tzinfo=UTC)
    monday = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)
    report = validate_candles(
        [candle(friday), candle(monday)],
        timeframe="M1",
        expected_open=lambda previous, candidate: candidate.weekday() < 5 and candidate.hour < 22,
    )
    assert report["missing_candle_count"] == 0


def test_recovery_ranges_merge_adjacent_missing_intervals():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    ranges = recoverable_ranges(
        [
            {
                "missing_timestamps": [
                    (start + timedelta(minutes=1)).isoformat(),
                    (start + timedelta(minutes=2)).isoformat(),
                    (start + timedelta(minutes=4)).isoformat(),
                ]
            }
        ],
        timeframe="M1",
    )
    assert ranges == [
        (start + timedelta(minutes=1), start + timedelta(minutes=3)),
        (start + timedelta(minutes=4), start + timedelta(minutes=5)),
    ]


def test_market_closed_is_not_reported_stale():
    state = freshness_state(
        datetime(2026, 1, 1, tzinfo=UTC),
        now=datetime(2026, 1, 5, tzinfo=UTC),
        market_open=False,
        max_delay_seconds=60,
    )
    assert state["status"] == "market_closed"


def test_feed_comparison_reports_price_breaches_and_unmatched():
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    report = compare_candles([candle(stamp)], [candle(stamp, 101)], tolerance=0.5)
    assert report["matched_count"] == 1
    assert report["breach_count"] == 1


def test_video_clock_requires_anchors_and_refuses_extrapolation():
    anchors = [
        (0, datetime(2026, 1, 1, tzinfo=UTC)),
        (1000, datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC)),
        (2000, datetime(2026, 1, 1, 0, 0, 2, tzinfo=UTC)),
    ]
    result = map_video_time(1000, anchors)
    assert result["median_anchor_residual_ms"] == 0
    with pytest.raises(ValueError, match="outside"):
        map_video_time(3000, anchors)
    with pytest.raises(ValueError, match="three"):
        map_video_time(0, anchors[:2])


def test_validation_marks_unordered_candles_as_needing_attention():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    report = validate_candles(
        [candle(start + timedelta(minutes=1)), candle(start)],
        timeframe="M1",
        requested_count=2,
    )
    assert report["chronological"] is False
    assert report["status"] == "needs_attention"


def test_feed_comparison_requires_matching_timestamp_coverage():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    left = [candle(start), candle(start + timedelta(minutes=1))]
    right = [candle(start)]
    report = compare_candles(left, right, tolerance=0.5)
    assert report["matched_count"] == 1
    assert report["left_only_count"] == 1
    assert report["right_only_count"] == 0
    assert report["status"] == "needs_attention"


def test_feed_comparison_rejects_duplicate_timestamps():
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    report = compare_candles(
        [candle(stamp), candle(stamp)],
        [candle(stamp)],
        tolerance=0.5,
    )
    assert report["left_duplicate_count"] == 1
    assert report["status"] == "needs_attention"


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_feed_comparison_rejects_non_finite_ohlc_values(bad_value):
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    invalid = candle(stamp)
    invalid["close"] = bad_value
    report = compare_candles([invalid], [candle(stamp)], tolerance=0.5)
    assert report["left_invalid_count"] == 1
    assert report["status"] == "needs_attention"


def test_feed_comparison_rejects_impossible_ohlc_geometry():
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    invalid = candle(stamp)
    invalid["high"] = invalid["open"] - 1
    report = compare_candles([invalid], [candle(stamp)], tolerance=0.5)
    assert report["left_invalid_count"] == 1
    assert report["status"] == "needs_attention"


@pytest.mark.parametrize("tolerance", [float("nan"), float("inf"), float("-inf")])
def test_feed_comparison_requires_finite_tolerance(tolerance):
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="finite"):
        compare_candles([candle(stamp)], [candle(stamp)], tolerance=tolerance)
