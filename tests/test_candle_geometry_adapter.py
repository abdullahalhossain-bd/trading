import pytest

from trading_intelligence.video.candle_geometry_adapter import geometry_to_candle_shapes


def test_converts_native_bullish_and_bearish_pixel_candidates():
    detected = [
        {
            "x_center": 10,
            "high_y": 5,
            "low_y": 25,
            "body_top_y": 10,
            "body_bottom_y": 20,
            "direction_candidate": "bullish_color_candidate",
        },
        {
            "x_center": 20,
            "high_y": 3,
            "low_y": 28,
            "body_top_y": 8,
            "body_bottom_y": 22,
            "direction_candidate": "bearish_color_candidate",
        },
    ]

    result = geometry_to_candle_shapes(detected, video_timestamp_ms=12345)

    assert result[0]["open"] == -20
    assert result[0]["close"] == -10
    assert result[0]["high"] == -5
    assert result[0]["low"] == -25
    assert result[1]["open"] == -8
    assert result[1]["close"] == -22
    assert "video_timestamp_ms" not in result[0]
    assert result[1]["video_timestamp_ms"] == 12345


def test_skips_unknown_direction_and_unresolved_body():
    detected = [
        {
            "x_center": 10,
            "high_y": 5,
            "low_y": 25,
            "body_top_y": 10,
            "body_bottom_y": 20,
            "direction_candidate": "unknown_color",
        },
        {
            "x_center": 20,
            "high_y": 5,
            "low_y": 25,
            "body_top_y": None,
            "body_bottom_y": None,
            "direction_candidate": "bullish_color_candidate",
        },
    ]

    assert geometry_to_candle_shapes(detected) == []


def test_rejects_out_of_order_geometry():
    detected = [
        {
            "x_center": 20,
            "high_y": 5,
            "low_y": 25,
            "body_top_y": 10,
            "body_bottom_y": 20,
            "direction_candidate": "bullish_color_candidate",
        },
        {
            "x_center": 10,
            "high_y": 5,
            "low_y": 25,
            "body_top_y": 10,
            "body_bottom_y": 20,
            "direction_candidate": "bearish_color_candidate",
        },
    ]

    with pytest.raises(ValueError, match="left-to-right"):
        geometry_to_candle_shapes(detected)


def test_validates_video_timestamp():
    with pytest.raises(ValueError, match="non-negative integer"):
        geometry_to_candle_shapes([], video_timestamp_ms=True)
