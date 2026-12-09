"""Robust price-axis calibration with explicit anchor residual diagnostics."""

from __future__ import annotations

from itertools import combinations
from math import isfinite
from statistics import median
from typing import Any


class PriceAxisCalibrationError(ValueError):
    """Raised when price-axis anchors cannot support a reliable calibration."""


def calibrate_price_axis_robust(
    anchors: list[dict[str, float]],
    *,
    inlier_tolerance: float,
    minimum_inlier_ratio: float = 0.75,
) -> dict[str, Any]:
    """Fit a linear pixel-y-to-price model using pair hypotheses and consensus.

    The function is intentionally conservative: at least three anchors are
    required, outliers are excluded from the final least-squares fit, and a
    weak consensus raises rather than returning a guessed calibration.
    """
    if len(anchors) < 3:
        raise PriceAxisCalibrationError("At least three price anchors are required.")
    if not isfinite(inlier_tolerance) or inlier_tolerance <= 0:
        raise PriceAxisCalibrationError("inlier_tolerance must be finite and positive.")
    if not 0.5 <= minimum_inlier_ratio <= 1.0:
        raise PriceAxisCalibrationError("minimum_inlier_ratio must be between 0.5 and 1.")

    points: list[tuple[float, float]] = []
    for anchor in anchors:
        try:
            pixel_y = float(anchor["pixel_y"])
            price = float(anchor["price"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PriceAxisCalibrationError("Each anchor needs numeric pixel_y and price.") from exc
        if not isfinite(pixel_y) or not isfinite(price):
            raise PriceAxisCalibrationError("Price-axis anchors must be finite.")
        points.append((pixel_y, price))

    if len({point[0] for point in points}) < 3:
        raise PriceAxisCalibrationError("At least three distinct pixel positions are required.")

    hypotheses = []
    for first, second in combinations(points, 2):
        if first[0] == second[0]:
            continue
        slope = (second[1] - first[1]) / (second[0] - first[0])
        intercept = first[1] - slope * first[0]
        residuals = [abs((slope * x + intercept) - y) for x, y in points]
        inliers = [index for index, error in enumerate(residuals) if error <= inlier_tolerance]
        hypotheses.append((len(inliers), median(residuals[index] for index in inliers), inliers))

    if not hypotheses:
        raise PriceAxisCalibrationError("No valid price-axis calibration hypothesis exists.")
    _, _, inlier_indices = max(hypotheses, key=lambda item: (item[0], -item[1]))
    inlier_ratio = len(inlier_indices) / len(points)
    if inlier_ratio < minimum_inlier_ratio or len(inlier_indices) < 3:
        raise PriceAxisCalibrationError(
            "Price-axis anchors do not have sufficient consensus; review OCR anchors."
        )

    selected = [points[index] for index in inlier_indices]
    mean_x = sum(point[0] for point in selected) / len(selected)
    mean_y = sum(point[1] for point in selected) / len(selected)
    denominator = sum((x - mean_x) ** 2 for x, _ in selected)
    if denominator <= 0:
        raise PriceAxisCalibrationError("Price-axis calibration is singular.")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in selected) / denominator
    intercept = mean_y - slope * mean_x
    residuals = [abs((slope * x + intercept) - y) for x, y in selected]

    return {
        "price_per_pixel": slope,
        "intercept": intercept,
        "anchor_count": len(points),
        "inlier_count": len(selected),
        "inlier_ratio": round(inlier_ratio, 6),
        "max_inlier_error": max(residuals),
        "median_inlier_error": median(residuals),
        "rejected_anchor_indices": [
            index for index in range(len(points)) if index not in inlier_indices
        ],
        "method": "pair_consensus_least_squares_v1",
        "status": "calibrated_needs_visual_review",
    }
