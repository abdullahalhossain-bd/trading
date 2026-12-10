import pytest

from trading_intelligence.video.price_axis_calibration import (
    PriceAxisCalibrationError,
    calibrate_price_axis_robust,
)


def test_robust_price_axis_calibration_rejects_one_bad_anchor() -> None:
    result = calibrate_price_axis_robust(
        [
            {"pixel_y": 100, "price": 2050.0},
            {"pixel_y": 200, "price": 2045.0},
            {"pixel_y": 300, "price": 2040.0},
            {"pixel_y": 400, "price": 2100.0},
        ],
        inlier_tolerance=0.05,
    )

    assert result["inlier_count"] == 3
    assert result["rejected_anchor_indices"] == [3]
    assert result["price_per_pixel"] == pytest.approx(-0.05)
    assert result["status"] == "calibrated_needs_visual_review"


def test_robust_price_axis_calibration_rejects_weak_consensus() -> None:
    with pytest.raises(PriceAxisCalibrationError, match="three"):
        calibrate_price_axis_robust(
            [
                {"pixel_y": 100, "price": 1.0},
                {"pixel_y": 200, "price": 2.0},
            ],
            inlier_tolerance=0.01,
        )


def test_robust_price_axis_calibration_rejects_non_finite_anchor() -> None:
    with pytest.raises(PriceAxisCalibrationError, match="finite"):
        calibrate_price_axis_robust(
            [
                {"pixel_y": 100, "price": 1.0},
                {"pixel_y": 200, "price": 2.0},
                {"pixel_y": 300, "price": float("nan")},
            ],
            inlier_tolerance=0.01,
        )


def _axis_word(text: str, y: int, *, x: int = 930, confidence: float = 0.96) -> dict:
    return {
        "text": text,
        "confidence": confidence,
        "box": {"left": x, "top": y - 6, "width": 50, "height": 12},
    }


def test_ocr_price_axis_extraction_uses_right_edge_and_rejects_one_outlier() -> None:
    from trading_intelligence.video.price_axis_calibration import (
        extract_price_axis_calibration,
    )

    words = [
        _axis_word("2050.0", 100),
        _axis_word("2045.0", 200),
        _axis_word("2040.0", 300),
        _axis_word("2100.0", 400),  # OCR outlier should be excluded by consensus.
        _axis_word("9999.0", 250, x=450),  # Plot text is not a price-axis label.
    ]
    result = extract_price_axis_calibration(words, image_width=1000, image_height=500)

    assert result["status"] == "calibrated_needs_visual_review"
    assert result["quality"]["anchor_count"] == 4
    assert result["quality"]["inlier_count"] == 3
    assert result["quality"]["inlier_ratio"] == 0.75
    assert len(result["price_axis_anchors"]) == 3
    assert result["calibration_id"]


def test_ocr_price_axis_extraction_fails_closed_on_low_confidence_or_bad_scale() -> None:
    from trading_intelligence.video.price_axis_calibration import (
        extract_price_axis_calibration,
    )

    low_confidence = [
        _axis_word("2050.0", 100, confidence=0.4),
        _axis_word("2045.0", 200, confidence=0.4),
        _axis_word("2040.0", 300, confidence=0.4),
    ]
    assert (
        extract_price_axis_calibration(low_confidence, image_width=1000, image_height=500)["status"]
        == "rejected"
    )

    non_linear = [
        _axis_word("2050.0", 100),
        _axis_word("2045.0", 200),
        _axis_word("2048.0", 300),
    ]
    assert (
        extract_price_axis_calibration(non_linear, image_width=1000, image_height=500)["status"]
        == "rejected"
    )


def test_ocr_price_axis_extraction_ignores_numbers_outside_right_scale() -> None:
    from trading_intelligence.video.price_axis_calibration import (
        extract_price_axis_calibration,
    )

    words = [
        _axis_word("2050.0", 100, x=500),
        _axis_word("2045.0", 200, x=500),
        _axis_word("2040.0", 300, x=500),
    ]
    result = extract_price_axis_calibration(words, image_width=1000, image_height=500)
    assert result["status"] == "rejected"
    assert result["reason"] == "fewer_than_three_distinct_axis_labels"


def test_ocr_price_axis_extraction_accepts_consistent_medium_confidence_ticks() -> None:
    from trading_intelligence.video.price_axis_calibration import (
        extract_price_axis_calibration,
    )

    words = [
        _axis_word("2050.0", 100, confidence=0.52),
        _axis_word("2045.0", 300, confidence=0.58),
        _axis_word("2040.0", 500, confidence=0.61),
    ]
    result = extract_price_axis_calibration(words, image_width=1000, image_height=600)

    assert result["status"] == "calibrated_needs_visual_review"
    assert result["quality"]["inlier_count"] == 3
    assert result["quality"]["vertical_coverage"] >= 0.20


def test_pixel_space_consensus_resists_interleaved_price_ocr_outliers() -> None:
    from trading_intelligence.video.price_axis_calibration import (
        extract_price_axis_calibration,
    )

    words = [
        _axis_word("4200.00", 100),
        _axis_word("4500.00", 150),
        _axis_word("4190.00", 200),
        _axis_word("2000.00", 250),
        _axis_word("4180.00", 300),
        _axis_word("6000.00", 350),
        _axis_word("4170.00", 400),
    ]
    result = extract_price_axis_calibration(words, image_width=1000, image_height=500)

    assert result["status"] == "calibrated_needs_visual_review"
    assert result["quality"]["inlier_count"] == 4
    assert result["quality"]["anchor_count"] == 7
    assert result["method"] == "pair_consensus_pixel_tolerance_v2"


def test_conflicting_ocr_values_on_same_axis_row_are_not_averaged() -> None:
    from trading_intelligence.video.price_axis_calibration import (
        extract_price_axis_calibration,
    )

    words = [
        _axis_word("2050.00", 100, confidence=0.61),
        _axis_word("2090.00", 101, confidence=0.59),
        _axis_word("2045.00", 300),
        _axis_word("2040.00", 500),
    ]
    result = extract_price_axis_calibration(words, image_width=1000, image_height=600)

    assert result["status"] == "rejected"
    assert result["reason"] == "fewer_than_three_distinct_axis_labels"
    assert len(result["conflicting_rows"]) == 1
    assert result["conflicting_rows"][0]["prices"] == [2050.0, 2090.0]


def test_normalized_chart_y_maps_to_price_only_inside_calibrated_axis_roi():
    from trading_intelligence.video.price_axis_calibration import map_normalized_y_to_price

    calibration = {
        "status": "calibrated_needs_visual_review",
        "calibration_id": "axis-1",
        "method": "pair_consensus_pixel_tolerance_v2",
        "image_height": 1000,
        "mapping": {"price_per_pixel": -1.0, "intercept": 5000.0},
        "roi": {"y_min": 0.1, "y_max": 0.9},
    }

    mapped = map_normalized_y_to_price(calibration, 0.5)
    outside = map_normalized_y_to_price(calibration, 0.95)

    assert mapped["status"] == "candidate_requires_visual_review"
    assert mapped["price"] == pytest.approx(4500.0)
    assert mapped["ground_truth"] is False
    assert outside["status"] == "unavailable"
    assert outside["reason"] == "outside_calibrated_axis_roi"
