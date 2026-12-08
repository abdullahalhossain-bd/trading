from __future__ import annotations

import re
from itertools import combinations
from typing import Any


DETECTOR_VERSION = "ocr_price_axis_robust_linear_v1"
_NUMBER = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")


def _parse_tick_price(text: str) -> float | None:
    value = text.strip().replace(" ", "")
    if not _NUMBER.fullmatch(value):
        return None
    try:
        parsed = float(value.replace(",", ""))
    except ValueError:
        return None
    return parsed if parsed > 0 else None


def _fit_axis(ticks: list[dict[str, Any]], region_height: int) -> dict[str, Any]:
    if len(ticks) < 2:
        return {
            "status": "insufficient_axis_ticks",
            "tick_count": len(ticks),
            "inlier_count": 0,
            "mapping": None,
            "residual_px": None,
        }

    tolerance_px = max(4.0, region_height * 0.012)
    best: list[dict[str, Any]] = []
    for first, second in combinations(ticks, 2):
        dy = second["y_px"] - first["y_px"]
        if abs(dy) < 2:
            continue
        slope = (second["price"] - first["price"]) / dy
        # Standard chart axes have higher prices toward the top of the image.
        if slope >= 0:
            continue
        intercept = first["price"] - slope * first["y_px"]
        inliers = [
            tick
            for tick in ticks
            if abs((slope * tick["y_px"] + intercept) - tick["price"])
            / max(abs(slope), 1e-12)
            <= tolerance_px
        ]
        if len(inliers) > len(best):
            best = inliers

    if len(best) < 2:
        return {
            "status": "axis_ticks_inconsistent",
            "tick_count": len(ticks),
            "inlier_count": len(best),
            "mapping": None,
            "residual_px": None,
            "outlier_count": len(ticks) - len(best),
        }

    mean_y = sum(item["y_px"] for item in best) / len(best)
    mean_price = sum(item["price"] for item in best) / len(best)
    denominator = sum((item["y_px"] - mean_y) ** 2 for item in best)
    if denominator <= 0:
        return {
            "status": "axis_ticks_not_separated",
            "tick_count": len(ticks),
            "inlier_count": len(best),
            "mapping": None,
            "residual_px": None,
        }
    slope = sum(
        (item["y_px"] - mean_y) * (item["price"] - mean_price) for item in best
    ) / denominator
    intercept = mean_price - slope * mean_y
    if slope >= 0:
        return {
            "status": "axis_orientation_invalid",
            "tick_count": len(ticks),
            "inlier_count": len(best),
            "mapping": None,
            "residual_px": None,
        }

    residuals_px = [
        abs((slope * item["y_px"] + intercept) - item["price"]) / abs(slope)
        for item in best
    ]
    residual_px = sum(residuals_px) / len(residuals_px)
    if residual_px > tolerance_px:
        return {
            "status": "axis_fit_residual_too_high",
            "tick_count": len(ticks),
            "inlier_count": len(best),
            "mapping": None,
            "residual_px": round(residual_px, 3),
            "outlier_count": len(ticks) - len(best),
        }

    return {
        "status": "calibrated_unverified" if len(best) == 2 else "calibrated_multi_tick_unverified",
        "tick_count": len(ticks),
        "inlier_count": len(best),
        "outlier_count": len(ticks) - len(best),
        "residual_px": round(residual_px, 3),
        "tolerance_px": round(tolerance_px, 3),
        "mapping": {
            "price_per_pixel_y": round(slope, 10),
            "price_at_y_zero": round(intercept, 10),
            "orientation": "price_decreases_as_image_y_increases",
        },
        "interpretation_status": "unverified_axis_calibration",
    }


def calibrate_chart_price_axis(
    ocr: dict[str, Any],
    chart_structure: dict[str, Any],
) -> dict[str, Any]:
    """Calibrate image y coordinates from OCR price ticks near the plot's right edge.

    This returns unverified pixel-to-price candidates only. It does not confirm OHLC
    values, chart identity, candle direction, or market data.
    """
    width = ocr.get("image_width")
    height = ocr.get("image_height")
    region = chart_structure.get("chart_region_candidate")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        return {"detector": DETECTOR_VERSION, "status": "invalid_image_dimensions", "ticks": []}
    if not isinstance(region, dict) or not isinstance(region.get("bbox"), dict):
        return {
            "detector": DETECTOR_VERSION,
            "status": "chart_region_unavailable",
            "ticks": [],
            "price_candidates": [],
        }

    bbox = region["bbox"]
    x0, y0 = int(bbox["x"]), int(bbox["y"])
    region_width, region_height = int(bbox["width"]), int(bbox["height"])
    if region_width <= 0 or region_height <= 0:
        return {"detector": DETECTOR_VERSION, "status": "invalid_chart_region", "ticks": []}

    # Price labels normally sit just to the right of the plotting area. Keep the
    # search band narrow enough to avoid prices spoken or drawn elsewhere.
    x_threshold = x0 + region_width * 0.72
    y_min = max(0, y0 - max(5, int(region_height * 0.04)))
    y_max = min(height, y0 + region_height + max(5, int(region_height * 0.04)))
    ticks = []
    for word in ocr.get("words", [])[:500]:
        if not isinstance(word, dict) or float(word.get("confidence", 0)) < 0.45:
            continue
        box = word.get("box") or {}
        try:
            left, top = int(box["left"]), int(box["top"])
            word_width, word_height = int(box["width"]), int(box["height"])
        except (KeyError, TypeError, ValueError):
            continue
        center_x = left + word_width / 2
        center_y = top + word_height / 2
        if center_x < x_threshold or center_y < y_min or center_y > y_max:
            continue
        price = _parse_tick_price(str(word.get("text", "")))
        if price is None:
            continue
        ticks.append(
            {
                "text": str(word["text"]),
                "price": price,
                "x_px": round(center_x, 2),
                "y_px": round(center_y, 2),
                "ocr_confidence": float(word["confidence"]),
            }
        )

    # Collapse duplicate OCR readings at essentially the same y/price location.
    unique_ticks = []
    for tick in sorted(ticks, key=lambda item: item["y_px"]):
        if any(
            abs(tick["y_px"] - existing["y_px"]) <= 2
            and abs(tick["price"] - existing["price"]) <= max(1e-8, abs(tick["price"]) * 1e-7)
            for existing in unique_ticks
        ):
            continue
        unique_ticks.append(tick)

    fit = _fit_axis(unique_ticks, region_height)
    candidates = []
    mapping = fit.get("mapping")
    if mapping:
        slope = mapping["price_per_pixel_y"]
        intercept = mapping["price_at_y_zero"]
        for candle in chart_structure.get("candle_geometry_candidates", [])[:1000]:
            if not isinstance(candle, dict):
                continue
            body = candle.get("body") or {}
            upper = candle.get("upper_wick") or {}
            lower = candle.get("lower_wick") or {}
            try:
                body_top = float(body["y"])
                body_bottom = body_top + float(body["height"])
                upper_y = float(upper["y"])
                lower_y = float(lower["y"])
            except (KeyError, TypeError, ValueError):
                continue
            candidates.append(
                {
                    "color_class": candle.get("color_class"),
                    "geometry_quality": candle.get("geometry_quality"),
                    "high_price_candidate": round(slope * upper_y + intercept, 8),
                    "low_price_candidate": round(slope * lower_y + intercept, 8),
                    "body_top_price_candidate": round(slope * body_top + intercept, 8),
                    "body_bottom_price_candidate": round(slope * body_bottom + intercept, 8),
                    "source_pixel_y": {
                        "high": upper_y,
                        "low": lower_y,
                        "body_top": body_top,
                        "body_bottom": body_bottom,
                    },
                    "interpretation_status": "unverified_pixel_to_price_candidate",
                    "ohlc_status": "open_close_not_inferred",
                }
            )

    return {
        "detector": DETECTOR_VERSION,
        **fit,
        "chart_region_bbox": bbox,
        "tick_search_band": {
            "x_min_px": round(x_threshold, 2),
            "y_min_px": y_min,
            "y_max_px": y_max,
        },
        "ticks": unique_ticks,
        "price_candidates": candidates,
        "interpretation_status": "unverified_pixel_to_price_mapping",
        "limitations": [
            "Only high-confidence numeric OCR words near the right edge of the detected plot are considered axis ticks.",
            "A linear scale is assumed; logarithmic, broken, or non-linear axes are unsupported.",
            "Two ticks permit a mathematical mapping but cannot independently validate OCR or scale correctness.",
            "Candle pixel geometry may be incomplete or misclassified; price candidates are not verified OHLC.",
            "Open and close are not inferred because candle color conventions and body direction are not verified.",
        ],
    }
