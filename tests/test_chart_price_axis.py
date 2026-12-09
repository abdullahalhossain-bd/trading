from trading_intelligence.video.chart_price_axis import (
    _fit_axis,
    _parse_tick_price,
    calibrate_chart_price_axis,
)


def test_parse_axis_price_supports_grouped_thousands() -> None:
    assert _parse_tick_price("4,200.50") == 4200.5
    assert _parse_tick_price("4200.5") == 4200.5
    assert _parse_tick_price("M15") is None
    assert _parse_tick_price("12:30") is None


def test_axis_fit_requires_two_ticks_and_correct_orientation() -> None:
    result = _fit_axis(
        [{"y_px": 100.0, "price": 4300.0}, {"y_px": 200.0, "price": 4200.0}],
        300,
    )
    assert result["status"] == "calibrated_unverified"
    assert result["mapping"]["price_per_pixel_y"] == -1.0

    insufficient = _fit_axis([{"y_px": 100.0, "price": 4300.0}], 300)
    assert insufficient["status"] == "insufficient_axis_ticks"


def test_axis_fit_rejects_inconsistent_tick_order() -> None:
    result = _fit_axis(
        [{"y_px": 100.0, "price": 4300.0}, {"y_px": 200.0, "price": 4400.0}],
        300,
    )
    assert result["status"] == "axis_ticks_inconsistent"
    assert result["mapping"] is None


def test_axis_fit_uses_consensus_to_reject_one_bad_ocr_tick() -> None:
    result = _fit_axis(
        [
            {"y_px": 50.0, "price": 4350.0},
            {"y_px": 100.0, "price": 4300.0},
            {"y_px": 150.0, "price": 4250.0},
            {"y_px": 200.0, "price": 4100.0},
        ],
        300,
    )
    assert result["status"] == "calibrated_multi_tick_unverified"
    assert result["inlier_count"] == 3
    assert result["outlier_count"] == 1
    assert result["mapping"]["price_per_pixel_y"] == -1.0



def test_axis_fit_rejects_non_linear_ticks_without_three_tick_consensus() -> None:
    result = _fit_axis(
        [
            {"y_px": 50.0, "price": 4400.0},
            {"y_px": 100.0, "price": 4300.0},
            {"y_px": 150.0, "price": 4150.0},
            {"y_px": 200.0, "price": 3900.0},
        ],
        300,
    )
    assert result["status"] == "axis_ticks_inconsistent"
    assert result["mapping"] is None
    assert result["inlier_count"] < 3
    assert result["outlier_count"] >= 1

def test_calibration_maps_candle_geometry_only_with_axis_ticks() -> None:
    ocr = {
        "image_width": 800,
        "image_height": 500,
        "words": [
            {
                "text": "4300.0",
                "confidence": 0.95,
                "box": {"left": 740, "top": 90, "width": 45, "height": 12},
            },
            {
                "text": "4200.0",
                "confidence": 0.95,
                "box": {"left": 740, "top": 190, "width": 45, "height": 12},
            },
            {
                "text": "BUY",
                "confidence": 0.99,
                "box": {"left": 745, "top": 250, "width": 30, "height": 12},
            },
        ],
    }
    structure = {
        "chart_region_candidate": {"bbox": {"x": 100, "y": 50, "width": 650, "height": 300}},
        "candle_geometry_candidates": [
            {
                "color_class": "bullish_color_candidate",
                "geometry_quality": "medium_heuristic",
                "body": {"x": 200, "y": 120, "width": 8, "height": 20},
                "upper_wick": {"y": 110},
                "lower_wick": {"y": 140},
            },
            {
                "color_class": "bearish_color_candidate",
                "geometry_quality": "low_heuristic",
                "body": {"x": 300, "y": 120, "width": 8, "height": 20},
                "upper_wick": {"y": 110},
                "lower_wick": {"y": 140},
            },
        ],
    }
    result = calibrate_chart_price_axis(ocr, structure)
    assert result["status"] == "calibrated_unverified"
    assert len(result["price_candidates"]) == 1
    assert result["rejected_geometry_candidate_count"] == 1
    candidate = result["price_candidates"][0]
    assert candidate["high_price_candidate"] == 4286.0
    assert candidate["low_price_candidate"] == 4256.0
    assert candidate["ohlc_status"] == "partial_high_low_only_open_close_unknown"
    assert candidate["partial_ohlc_candidate"] == {
        "open": None,
        "high": 4286.0,
        "low": 4256.0,
        "close": None,
    }


def test_calibration_does_not_map_without_chart_region_or_ticks() -> None:
    result = calibrate_chart_price_axis(
        {"image_width": 100, "image_height": 100, "words": []},
        {"chart_region_candidate": None, "candle_geometry_candidates": []},
    )
    assert result["status"] == "chart_region_unavailable"
    assert result["price_candidates"] == []


def test_axis_calibration_skips_malformed_and_non_finite_ocr_words() -> None:
    ocr = {
        "image_width": 800,
        "image_height": 500,
        "words": [
            {"text": "4300.0", "confidence": "bad", "box": {}},
            {
                "text": "4300.0",
                "confidence": float("nan"),
                "box": {"left": 740, "top": 90, "width": 45, "height": 12},
            },
            {
                "text": "4300.0",
                "confidence": 0.99,
                "box": {"left": 790, "top": 90, "width": 45, "height": 12},
            },
            {
                "text": "4300.0",
                "confidence": 0.99,
                "box": {"left": 740, "top": 90, "width": 45, "height": 12},
            },
            {
                "text": "4200.0",
                "confidence": 0.99,
                "box": {"left": 740, "top": 190, "width": 45, "height": 12},
            },
        ],
    }
    structure = {
        "chart_region_candidate": {"bbox": {"x": 100, "y": 50, "width": 650, "height": 300}},
        "candle_geometry_candidates": [],
    }

    result = calibrate_chart_price_axis(ocr, structure)

    assert result["status"] == "calibrated_unverified"
    assert [tick["price"] for tick in result["ticks"]] == [4300.0, 4200.0]


def test_axis_calibration_rejects_chart_region_outside_image() -> None:
    result = calibrate_chart_price_axis(
        {"image_width": 100, "image_height": 100, "words": []},
        {
            "chart_region_candidate": {"bbox": {"x": 80, "y": 10, "width": 30, "height": 50}},
            "candle_geometry_candidates": [],
        },
    )

    assert result["status"] == "invalid_chart_region"
    assert result["ticks"] == []


def test_axis_calibration_rejects_boolean_image_dimensions_and_bad_word_list() -> None:
    invalid_dimensions = calibrate_chart_price_axis(
        {"image_width": True, "image_height": 100, "words": []},
        {"chart_region_candidate": None},
    )
    assert invalid_dimensions["status"] == "invalid_image_dimensions"

    malformed_words = calibrate_chart_price_axis(
        {"image_width": 100, "image_height": 100, "words": "not-a-list"},
        {"chart_region_candidate": {"bbox": {"x": 0, "y": 0, "width": 100, "height": 100}}},
    )
    assert malformed_words["status"] == "insufficient_axis_ticks"


def test_parse_axis_price_rejects_float_overflow() -> None:
    assert _parse_tick_price("9" * 400) is None


def test_axis_fit_skips_malformed_and_non_finite_ticks() -> None:
    result = _fit_axis(
        [
            {"y_px": 100.0, "price": 4300.0},
            {"y_px": float("nan"), "price": 4250.0},
            {"y_px": 200.0, "price": 4200.0},
            {"y_px": 300.0, "price": float("inf")},
            {"y_px": True, "price": 4100.0},
            None,
        ],
        300,
    )
    assert result["status"] == "calibrated_unverified"
    assert result["tick_count"] == 2
    assert result["rejected_tick_count"] == 4


def test_axis_fit_rejects_non_finite_regression_intermediates() -> None:
    result = _fit_axis(
        [
            {"y_px": 1e200, "price": 1e308},
            {"y_px": 2e200, "price": 9e307},
            {"y_px": 3e200, "price": 8e307},
        ],
        300,
    )
    assert result["status"] == "axis_numeric_overflow"
    assert result["mapping"] is None


def test_axis_fit_rejects_invalid_region_height() -> None:
    result = _fit_axis(
        [{"y_px": 100.0, "price": 4300.0}, {"y_px": 200.0, "price": 4200.0}],
        float("inf"),
    )
    assert result["status"] == "invalid_axis_region"
    assert result["mapping"] is None
