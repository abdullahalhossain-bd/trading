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
