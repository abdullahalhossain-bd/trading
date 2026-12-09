from datetime import UTC, datetime

import pytest

from trading_intelligence.video.chart_axis import (
    calibrate_time_axis,
    market_time_at_pixel,
    reconstruct_ohlc_candidates,
)
from trading_intelligence.video.chart_matching import ChartMappingError


def test_time_axis_calibration_maps_pixel_to_utc_time():
    calibration = calibrate_time_axis(
        [
            {"pixel_x": 100, "market_time": "2026-12-08T10:00:00Z"},
            {"pixel_x": 300, "market_time": "2026-12-08T10:10:00Z"},
        ]
    )
    assert market_time_at_pixel(200, calibration) == datetime(
        2026, 12, 8, 10, 5, tzinfo=UTC
    )
    assert calibration["max_anchor_error_seconds"] == pytest.approx(0)


def test_time_axis_rejects_naive_timestamps():
    with pytest.raises(ChartMappingError, match="timezone-aware"):
        calibrate_time_axis(
            [
                {"pixel_x": 10, "market_time": datetime(2026, 12, 8, 10, 0)},
                {"pixel_x": 20, "market_time": datetime(2026, 12, 8, 10, 5)},
            ]
        )


def test_time_axis_rejects_non_increasing_market_time():
    with pytest.raises(ChartMappingError, match="increase"):
        calibrate_time_axis(
            [
                {"pixel_x": 10, "market_time": "2026-12-08T10:05:00Z"},
                {"pixel_x": 20, "market_time": "2026-12-08T10:00:00Z"},
            ]
        )


def test_reconstruction_keeps_unknown_color_open_close_null():
    result = reconstruct_ohlc_candidates(
        [
            {
                "candidate_id": "frame-1-candle-1",
                "x_center": 200,
                "high_y": 100,
                "low_y": 200,
                "body_top_y": 125,
                "body_bottom_y": 175,
                "direction_candidate": "unknown_color",
                "geometry_confidence_heuristic": 0.65,
            }
        ],
        price_calibration={
            "price_per_pixel": -0.1,
            "intercept": 2100.0,
            "max_anchor_error": 0.0,
        },
        time_calibration={
            "seconds_per_pixel": 3.0,
            "intercept_epoch_seconds": datetime(
                2026, 12, 8, 10, 0, tzinfo=UTC
            ).timestamp()
            - 300,
            "max_anchor_error_seconds": 0.0,
        },
        timeframe_seconds=300,
    )
    candle = result["candles"][0]
    assert candle["open"] is None
    assert candle["close"] is None
    assert candle["high"] == pytest.approx(2100.0)
    assert candle["low"] == pytest.approx(2090.0)
    assert candle["status"] == "incomplete_unknown_candle_direction"


def test_reconstruction_uses_explicit_color_convention_for_ohlc():
    result = reconstruct_ohlc_candidates(
        [
            {
                "x_center": 200,
                "high_y": 100,
                "low_y": 200,
                "body_top_y": 125,
                "body_bottom_y": 175,
                "direction_candidate": "bullish_color_candidate",
            }
        ],
        price_calibration={"price_per_pixel": -0.1, "intercept": 2100.0},
        time_calibration={
            "seconds_per_pixel": 3.0,
            "intercept_epoch_seconds": datetime(
                2026, 12, 8, 10, 0, tzinfo=UTC
            ).timestamp()
            - 300,
        },
        timeframe_seconds=300,
        color_direction_map={"bullish_color_candidate": "bullish"},
    )
    candle = result["candles"][0]
    assert candle["open"] == pytest.approx(2082.5)
    assert candle["close"] == pytest.approx(2087.5)
    assert candle["status"] == "ohlc_candidate_needs_mt5_verification"
