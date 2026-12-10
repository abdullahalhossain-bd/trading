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


def _calibrate_price_axis_pixel_consensus(
    anchors: list[dict[str, float]],
    *,
    pixel_tolerance: float = 3.0,
    minimum_inlier_ratio: float = 0.5,
) -> dict[str, Any]:
    """Find the strongest line consensus using a fixed pixel-space residual budget."""
    points = [(float(item["pixel_y"]), float(item["price"])) for item in anchors]
    if len(points) < 3:
        raise PriceAxisCalibrationError("At least three price anchors are required.")
    hypotheses = []
    for first, second in combinations(points, 2):
        if first[0] == second[0]:
            continue
        slope = (second[1] - first[1]) / (second[0] - first[0])
        if not isfinite(slope) or slope == 0:
            continue
        intercept = first[1] - slope * first[0]
        tolerance = max(abs(slope) * pixel_tolerance, 1e-10)
        residuals = [abs(slope * x + intercept - y) for x, y in points]
        inliers = [i for i, error in enumerate(residuals) if error <= tolerance]
        pixel_errors = [residuals[i] / abs(slope) for i in inliers]
        if inliers:
            hypotheses.append((len(inliers), median(pixel_errors), inliers))
    if not hypotheses:
        raise PriceAxisCalibrationError("No valid pixel-consensus hypothesis exists.")
    _, _, inlier_indices = max(hypotheses, key=lambda item: (item[0], -item[1]))
    inlier_ratio = len(inlier_indices) / len(points)
    if inlier_ratio < minimum_inlier_ratio or len(inlier_indices) < 3:
        raise PriceAxisCalibrationError(
            "Price-axis anchors do not have sufficient pixel-space consensus."
        )
    selected = [points[index] for index in inlier_indices]
    mean_x = sum(point[0] for point in selected) / len(selected)
    mean_y = sum(point[1] for point in selected) / len(selected)
    denominator = sum((x - mean_x) ** 2 for x, _ in selected)
    if denominator <= 0:
        raise PriceAxisCalibrationError("Price-axis calibration is singular.")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in selected) / denominator
    intercept = mean_y - slope * mean_x
    residuals = [abs(slope * x + intercept - y) for x, y in selected]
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
        "method": "pair_consensus_pixel_tolerance_v2",
        "status": "calibrated_needs_visual_review",
    }


def extract_price_axis_calibration(
    words: list[dict[str, Any]],
    *,
    image_width: int,
    image_height: int,
    min_confidence: float = 0.45,
) -> dict[str, Any]:
    """Extract right-axis numeric labels from OCR boxes and robustly fit the scale.

    Only labels in the far-right strip are considered. At least three distinct,
    vertically separated and monotonic labels must agree with a robust linear
    fit. Rejected results must never be used to authorize Zone Memory reuse.
    """
    import hashlib
    import json

    rejected = {
        "status": "rejected",
        "reason": "insufficient_right_axis_anchors",
        "anchors": [],
        "candidate_anchors": [],
        "conflicting_rows": [],
        "calibration_id": None,
    }
    if image_width <= 0 or image_height <= 0 or not isinstance(words, list):
        return {**rejected, "reason": "invalid_image_dimensions_or_ocr_words"}

    candidates: list[dict[str, Any]] = []
    for word in words:
        if not isinstance(word, dict) or not isinstance(word.get("box"), dict):
            continue
        box = word["box"]
        try:
            left = float(box["left"])
            top = float(box["top"])
            width = float(box["width"])
            height = float(box["height"])
            confidence = float(word.get("confidence", 0))
        except (KeyError, TypeError, ValueError):
            continue
        if not all(isfinite(value) for value in (left, top, width, height, confidence)):
            continue
        center_x = left + width / 2
        center_y = top + height / 2
        if confidence < min_confidence or width <= 0 or height <= 0:
            continue
        # Keep only text boxes physically adjacent to the right border; numeric
        # callouts inside the plot are not axis ticks even if they are on the right.
        if center_x < image_width * 0.90 or left + width < image_width * 0.96:
            continue
        if not image_height * 0.03 <= center_y <= image_height * 0.97:
            continue
        raw = str(word.get("text", "")).strip().replace(" ", "")
        if "," in raw and "." in raw:
            raw = raw.replace(",", "")
        elif "," in raw:
            decimal_digits = len(raw.rsplit(",", 1)[-1])
            raw = raw.replace(",", ".") if decimal_digits != 3 else raw.replace(",", "")
        try:
            price = float(raw)
        except ValueError:
            continue
        if not isfinite(price):
            continue
        candidates.append(
            {
                "pixel_y": center_y,
                "price": price,
                "confidence": confidence,
                "raw_text": str(word.get("text", "")).strip(),
            }
        )

    # Merge duplicate OCR detections at essentially the same vertical row.
    candidates.sort(key=lambda item: item["pixel_y"])
    grouped: list[list[dict[str, Any]]] = []
    for candidate in candidates:
        if grouped and candidate["pixel_y"] - grouped[-1][-1]["pixel_y"] <= max(
            2.0, image_height * 0.004
        ):
            grouped[-1].append(candidate)
        else:
            grouped.append([candidate])
    anchors: list[dict[str, float]] = []
    conflicting_rows: list[dict[str, Any]] = []
    for group in grouped:
        distinct_prices = {round(item["price"], 10) for item in group}
        if len(distinct_prices) > 1:
            ranked = sorted(group, key=lambda item: item["confidence"], reverse=True)
            confidence_gap = ranked[0]["confidence"] - ranked[1]["confidence"]
            if confidence_gap < 0.15:
                conflicting_rows.append(
                    {
                        "pixel_y": round(median(item["pixel_y"] for item in group), 2),
                        "prices": sorted(distinct_prices),
                        "confidence_gap": round(confidence_gap, 4),
                        "raw_texts": [str(item.get("raw_text", "")) for item in group],
                    }
                )
                continue
            chosen = ranked[0]
            anchors.append(
                {
                    "pixel_y": chosen["pixel_y"],
                    "price": chosen["price"],
                    "confidence": chosen["confidence"],
                }
            )
        else:
            anchors.append(
                {
                    "pixel_y": median(item["pixel_y"] for item in group),
                    "price": median(item["price"] for item in group),
                    "confidence": median(item["confidence"] for item in group),
                }
            )
    anchors.sort(key=lambda item: item["pixel_y"])
    candidate_anchors = [dict(item) for item in anchors]
    if len(anchors) < 3:
        return {
            **rejected,
            "reason": "fewer_than_three_distinct_axis_labels",
            "candidate_anchors": candidate_anchors,
            "conflicting_rows": conflicting_rows,
        }

    if len({round(item["price"], 10) for item in anchors}) < 3:
        return {
            **rejected,
            "reason": "fewer_than_three_distinct_prices",
            "candidate_anchors": candidate_anchors,
            "conflicting_rows": conflicting_rows,
        }
    if any(
        anchors[index + 1]["pixel_y"] - anchors[index]["pixel_y"] < image_height * 0.02
        for index in range(len(anchors) - 1)
    ):
        return {
            **rejected,
            "reason": "axis_labels_too_close",
            "candidate_anchors": candidate_anchors,
            "conflicting_rows": conflicting_rows,
        }
    price_span = max(item["price"] for item in anchors) - min(
        item["price"] for item in anchors
    )
    if price_span <= 0:
        return {
            **rejected,
            "reason": "zero_price_span",
            "candidate_anchors": candidate_anchors,
            "conflicting_rows": conflicting_rows,
        }
    try:
        fit = _calibrate_price_axis_pixel_consensus(
            anchors,
            pixel_tolerance=3.0,
            minimum_inlier_ratio=0.5,
        )
    except PriceAxisCalibrationError as exc:
        return {
            **rejected,
            "reason": "robust_fit_rejected",
            "detail": str(exc),
            "candidate_anchors": candidate_anchors,
            "conflicting_rows": conflicting_rows,
        }

    inlier_anchors = [
        anchor
        for index, anchor in enumerate(anchors)
        if index not in fit["rejected_anchor_indices"]
    ]
    inlier_anchors.sort(key=lambda item: item["pixel_y"])
    inlier_deltas = [
        inlier_anchors[index + 1]["price"] - inlier_anchors[index]["price"]
        for index in range(len(inlier_anchors) - 1)
    ]
    monotonic_increasing = all(delta > 0 for delta in inlier_deltas)
    monotonic_decreasing = all(delta < 0 for delta in inlier_deltas)
    if not (monotonic_increasing or monotonic_decreasing):
        return {
            **rejected,
            "reason": "non_monotonic_inlier_axis",
            "candidate_anchors": candidate_anchors,
            "conflicting_rows": conflicting_rows,
        }
    vertical_coverage = (
        max(anchor["pixel_y"] for anchor in inlier_anchors)
        - min(anchor["pixel_y"] for anchor in inlier_anchors)
    ) / image_height
    if vertical_coverage < 0.20:
        return {
            **rejected,
            "reason": "insufficient_vertical_axis_coverage",
            "candidate_anchors": candidate_anchors,
            "conflicting_rows": conflicting_rows,
        }

    normalized = [
        {
            "pixel_y": round(anchor["pixel_y"] / image_height, 5),
            "price": round(anchor["price"], 10),
            "confidence": round(anchor["confidence"], 4),
        }
        for anchor in inlier_anchors
    ]
    identity = {
        "method": "right_axis_ocr_consensus_v2_pixel",
        "anchors": [
            [round(item["pixel_y"], 3), round(item["price"], 8)] for item in normalized
        ],
    }
    calibration_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    return {
        "status": "calibrated_needs_visual_review",
        "reason": None,
        "calibration_id": calibration_id,
        "image_height": image_height,
        "method": fit["method"],
        "price_axis_anchors": normalized,
        "conflicting_rows": conflicting_rows,
        "roi": {
            "x_min": 0.84,
            "x_max": 1.0,
            "y_min": min(item["pixel_y"] for item in normalized),
            "y_max": max(item["pixel_y"] for item in normalized),
        },
        "mapping": {
            "price_per_pixel": fit["price_per_pixel"],
            "intercept": fit["intercept"],
        },
        "quality": {
            "anchor_count": fit["anchor_count"],
            "inlier_count": fit["inlier_count"],
            "inlier_ratio": fit["inlier_ratio"],
            "max_inlier_error": fit["max_inlier_error"],
            "median_inlier_error": fit["median_inlier_error"],
            "rejected_anchor_indices": fit["rejected_anchor_indices"],
            "mean_ocr_confidence": round(
                median(item["confidence"] for item in inlier_anchors), 4
            ),
            "vertical_coverage": round(vertical_coverage, 5),
            "conflicting_row_count": len(conflicting_rows),
        },
        "interpretation_status": "unverified_ocr_calibration",
    }



def map_normalized_y_to_price(
    calibration: dict[str, Any],
    y_normalized: float,
) -> dict[str, Any]:
    """Map a normalized chart Y coordinate through a reviewed linear axis fit."""
    if not isinstance(calibration, dict) or calibration.get("status") not in {
        "calibrated_needs_visual_review",
        "calibrated",
        "verified",
    }:
        return {"status": "unavailable", "reason": "price_axis_not_calibrated"}
    if isinstance(y_normalized, bool) or not isinstance(y_normalized, (int, float)):
        return {"status": "unavailable", "reason": "invalid_normalized_y"}
    if not isfinite(y_normalized) or not 0 <= y_normalized <= 1:
        return {"status": "unavailable", "reason": "normalized_y_out_of_bounds"}
    mapping = calibration.get("mapping")
    roi = calibration.get("roi")
    image_height = calibration.get("image_height")
    if not isinstance(mapping, dict) or not isinstance(roi, dict):
        return {"status": "unavailable", "reason": "calibration_mapping_missing"}
    if type(image_height) is not int or image_height <= 0:
        return {"status": "unavailable", "reason": "calibration_image_height_missing"}
    try:
        slope = float(mapping["price_per_pixel"])
        intercept = float(mapping["intercept"])
        y_min = float(roi["y_min"])
        y_max = float(roi["y_max"])
    except (KeyError, TypeError, ValueError):
        return {"status": "unavailable", "reason": "invalid_calibration_mapping"}
    if not all(isfinite(value) for value in (slope, intercept, y_min, y_max)):
        return {"status": "unavailable", "reason": "non_finite_calibration_mapping"}
    if not y_min <= y_normalized <= y_max:
        return {
            "status": "unavailable",
            "reason": "outside_calibrated_axis_roi",
            "calibrated_y_range": [y_min, y_max],
        }
    price = slope * (y_normalized * image_height) + intercept
    if not isfinite(price):
        return {"status": "unavailable", "reason": "mapped_price_not_finite"}
    return {
        "status": (
            "candidate_requires_visual_review"
            if calibration.get("status") == "calibrated_needs_visual_review"
            else "mapped_from_verified_axis"
        ),
        "price": price,
        "y_normalized": float(y_normalized),
        "calibration_id": calibration.get("calibration_id"),
        "method": calibration.get("method"),
        "ground_truth": False,
    }
