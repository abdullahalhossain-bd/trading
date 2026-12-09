from datetime import UTC, datetime

import pytest

from trading_intelligence.video.chart_matching import (
    ChartMappingError,
    calibrate_price_axis,
    map_video_time_to_market,
    match_chart_candles,
    price_at_pixel,
)


def test_price_axis_calibration_maps_two_labels():
    calibration = calibrate_price_axis(
        [
            {"pixel_y": 100, "price": 2050.0},
            {"pixel_y": 300, "price": 2040.0},
        ]
    )
    assert price_at_pixel(200, calibration) == pytest.approx(2045.0)
    assert calibration["max_anchor_error"] == pytest.approx(0.0)


def test_price_axis_rejects_single_anchor():
    with pytest.raises(ChartMappingError, match="two"):
        calibrate_price_axis([{"pixel_y": 10, "price": 2.0}])


def test_video_time_requires_explicit_timezone_aware_anchor():
    with pytest.raises(ChartMappingError, match="timezone-aware"):
        map_video_time_to_market(
            1000,
            anchor_video_timestamp_ms=0,
            anchor_market_time=datetime(2026, 12, 8, 10, 0),
        )


def test_video_time_mapping_uses_explicit_utc_anchor():
    market = map_video_time_to_market(
        62_000,
        anchor_video_timestamp_ms=2_000,
        anchor_market_time=datetime(2026, 12, 8, 10, 0, tzinfo=UTC),
    )
    assert market == datetime(2026, 12, 8, 10, 1, tzinfo=UTC)


def test_mt5_matching_requires_exact_time_and_ohlc_tolerance():
    stamp = "2026-12-08T10:00:00+00:00"
    chart = [{"timestamp": stamp, "open": 1.0, "high": 1.2, "low": 0.9, "close": 1.1}]
    mt5 = [{"timestamp": stamp, "open": 1.0, "high": 1.2, "low": 0.9, "close": 1.1}]
    result = match_chart_candles(chart, mt5, timeframe_seconds=300, price_tolerance=0.001)
    assert result["status"] == "verified"
    assert result["matched_count"] == 1


def test_mt5_matching_does_not_guess_nearest_timestamp():
    chart = [
        {"timestamp": "2026-12-08T10:01:00Z", "open": 1.0, "high": 1.2, "low": 0.9, "close": 1.1}
    ]
    mt5 = [
        {"timestamp": "2026-12-08T10:00:00Z", "open": 1.0, "high": 1.2, "low": 0.9, "close": 1.1}
    ]
    result = match_chart_candles(chart, mt5, timeframe_seconds=300, price_tolerance=0.001)
    assert result["status"] == "needs_review"
    assert result["results"][0]["status"] == "unmatched_no_exact_mt5_bar"


def test_mt5_matching_reports_ohlc_mismatch():
    stamp = "2026-12-08T10:00:00Z"
    chart = [{"timestamp": stamp, "open": 1.0, "high": 1.3, "low": 0.9, "close": 1.1}]
    mt5 = [{"timestamp": stamp, "open": 1.0, "high": 1.2, "low": 0.9, "close": 1.1}]
    result = match_chart_candles(chart, mt5, timeframe_seconds=300, price_tolerance=0.001)
    assert result["status"] == "needs_review"
    assert result["results"][0]["status"] == "ohlc_mismatch"


def test_mt5_matching_rejects_naive_timestamps():
    with pytest.raises(ChartMappingError, match="timezone-aware"):
        match_chart_candles(
            [{"timestamp": "2026-12-08T10:00:00", "open": 1, "high": 2, "low": 0, "close": 1}],
            [],
            timeframe_seconds=60,
            price_tolerance=0.01,
        )
