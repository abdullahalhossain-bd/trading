from __future__ import annotations

import re
from itertools import combinations
from math import isfinite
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
    return parsed if isfinite(parsed) and parsed > 0 else None


def _fit_axis(ticks: list[dict[str, Any]], region_height: int) -> dict[str, Any]:
    raw_tick_count = len(ticks)
    if (
        isinstance(region_height, bool)
        or not isinstance(region_height, (int, float))
        or not isfinite(region_height)
        or region_height <= 0
    ):
        return {
            "status": "invalid_axis_region",
            "tick_count": 0,
            "inlier_count": 0,
            "mapping": None,
            "residual_px": None,
            "rejected_tick_count": raw_tick_count,
        }

    valid_ticks = []
    for tick in ticks:
        if not isinstance(tick, dict):
            continue
        y_value, price_value = tick.get("y_px"), tick.get("price")
        if isinstance(y_value, bool) or isinstance(price_value, bool):
            continue
        try:
            y_px, price = float(y_value), float(price_value)
        except (TypeError, ValueError, OverflowError):
            continue
        if not isfinite(y_px) or not isfinite(price) or price <= 0:
            continue
        valid_ticks.append({**tick, "y_px": y_px, "price": price})

    rejected_tick_count = raw_tick_count - len(valid_ticks)
    if len(valid_ticks) < 2:
        return {
            "status": "insufficient_axis_ticks",
            "tick_count": len(valid_ticks),
            "inlier_count": 0,
            "mapping": None,
            "residual_px": None,
            "rejected_tick_count": rejected_tick_count,
        }

    tolerance_px = max(4.0, float(region_height) * 0.012)
    if not isfinite(tolerance_px):
        return {
            "status": "axis_numeric_overflow",
            "tick_count": len(valid_ticks),
            "inlier_count": 0,
            "mapping": None,
            "residual_px": None,
            "rejected_tick_count": rejected_tick_count,
        }

    best: list[dict[str, Any]] = []
    for first, second in combinations(valid_ticks, 2):
        dy = second["y_px"] - first["y_px"]
        if not isfinite(dy) or abs(dy) < 2:
            continue
        price_delta = second["price"] - first["price"]
        slope = price_delta / dy
        if not isfinite(slope) or slope >= 0:
            continue
        inliers = []
        for tick in valid_ticks:
            predicted = first["price"] + slope * (tick["y_px"] - first["y_px"])
            if not isfinite(predicted):
                continue
            residual = abs(predicted - tick["price"])
            if isfinite(residual) and abs(slope) > 0 and residual / abs(slope) <= tolerance_px:
                inliers.append(tick)
        if len(inliers) > len(best):
            best = inliers

    # When three or more OCR ticks are available, require at least three to agree.
    # A lone pair can fit almost any linear scale and must not override conflicting ticks.
    if len(best) < 2 or (len(valid_ticks) >= 3 and len(best) < 3):
        return {
            "status": "axis_ticks_inconsistent",
            "tick_count": len(valid_ticks),
            "inlier_count": len(best),
            "mapping": None,
            "residual_px": None,
            "outlier_count": len(valid_ticks) - len(best),
            "rejected_tick_count": rejected_tick_count,
        }

    mean_y = sum(item["y_px"] / len(best) for item in best)
    mean_price = sum(item["price"] / len(best) for item in best)
    y_offsets = [item["y_px"] - mean_y for item in best]
    price_offsets = [item["price"] - mean_price for item in best]
    denominator = sum(offset * offset for offset in y_offsets)
    numerator = sum(
        y_offset * price_offset
        for y_offset, price_offset in zip(y_offsets, price_offsets, strict=True)
    )
    if not isfinite(denominator) or not isfinite(numerator):
        return {
            "status": "axis_numeric_overflow",
            "tick_count": len(valid_ticks),
            "inlier_count": len(best),
            "mapping": None,
            "residual_px": None,
            "outlier_count": len(valid_ticks) - len(best),
            "rejected_tick_count": rejected_tick_count,
        }
    if denominator <= 0:
        return {
            "status": "axis_ticks_not_separated",
            "tick_count": len(valid_ticks),
            "inlier_count": len(best),
            "mapping": None,
            "residual_px": None,
            "rejected_tick_count": rejected_tick_count,
        }
    slope = numerator / denominator
    intercept = mean_price - slope * mean_y
    if not isfinite(slope) or not isfinite(intercept):
        return {
            "status": "axis_numeric_overflow",
            "tick_count": len(valid_ticks),
            "inlier_count": len(best),
            "mapping": None,
            "residual_px": None,
            "outlier_count": len(valid_ticks) - len(best),
            "rejected_tick_count": rejected_tick_count,
        }
    if slope >= 0:
        return {
            "status": "axis_orientation_invalid",
            "tick_count": len(valid_ticks),
            "inlier_count": len(best),
            "mapping": None,
            "residual_px": None,
            "rejected_tick_count": rejected_tick_count,
        }

    residuals_px = []
    for item in best:
        residual = abs((slope * item["y_px"] + intercept) - item["price"])
        residual_px_value = residual / abs(slope)
        if not isfinite(residual_px_value):
            return {
                "status": "axis_numeric_overflow",
                "tick_count": len(valid_ticks),
                "inlier_count": len(best),
                "mapping": None,
                "residual_px": None,
                "outlier_count": len(valid_ticks) - len(best),
                "rejected_tick_count": rejected_tick_count,
            }
        residuals_px.append(residual_px_value)
    residual_px = sum(residuals_px) / len(residuals_px)
    if not isfinite(residual_px):
        return {
            "status": "axis_numeric_overflow",
            "tick_count": len(valid_ticks),
            "inlier_count": len(best),
            "mapping": None,
            "residual_px": None,
            "outlier_count": len(valid_ticks) - len(best),
            "rejected_tick_count": rejected_tick_count,
        }
    if residual_px > tolerance_px:
        return {
            "status": "axis_fit_residual_too_high",
            "tick_count": len(valid_ticks),
            "inlier_count": len(best),
            "mapping": None,
            "residual_px": round(residual_px, 3),
            "outlier_count": len(valid_ticks) - len(best),
            "rejected_tick_count": rejected_tick_count,
        }

    return {
        "status": "calibrated_unverified" if len(best) == 2 else "calibrated_multi_tick_unverified",
        "tick_count": len(valid_ticks),
        "inlier_count": len(best),
        "outlier_count": len(valid_ticks) - len(best),
        "rejected_tick_count": rejected_tick_count,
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
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
    ):
        return {"detector": DETECTOR_VERSION, "status": "invalid_image_dimensions", "ticks": []}
    if not isinstance(region, dict) or not isinstance(region.get("bbox"), dict):
        return {
            "detector": DETECTOR_VERSION,
            "status": "chart_region_unavailable",
            "ticks": [],
            "price_candidates": [],
        }

    bbox = region["bbox"]
    try:
        x0, y0 = int(bbox["x"]), int(bbox["y"])
        region_width, region_height = int(bbox["width"]), int(bbox["height"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return {"detector": DETECTOR_VERSION, "status": "invalid_chart_region", "ticks": []}
    if (
        x0 < 0
        or y0 < 0
        or region_width <= 0
        or region_height <= 0
        or x0 + region_width > width
        or y0 + region_height > height
    ):
        return {"detector": DETECTOR_VERSION, "status": "invalid_chart_region", "ticks": []}

    # Price labels normally sit just to the right of the plotting area. Keep the
    # search band narrow enough to avoid prices spoken or drawn elsewhere.
    x_threshold = x0 + region_width * 0.72
    y_min = max(0, y0 - max(5, int(region_height * 0.04)))
    y_max = min(height, y0 + region_height + max(5, int(region_height * 0.04)))
    ticks = []
    words = ocr.get("words", [])
    if not isinstance(words, list):
        words = []
    for word in words[:500]:
        if not isinstance(word, dict):
            continue
        try:
            confidence = float(word.get("confidence", 0))
            box = word.get("box") or {}
            left, top = int(box["left"]), int(box["top"])
            word_width, word_height = int(box["width"]), int(box["height"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if (
            not isfinite(confidence)
            or confidence < 0.45
            or left < 0
            or top < 0
            or word_width <= 0
            or word_height <= 0
            or left + word_width > width
            or top + word_height > height
        ):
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
                "ocr_confidence": confidence,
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
    rejected_geometry_count = 0
    mapping = fit.get("mapping")
    if mapping:
        slope = mapping["price_per_pixel_y"]
        intercept = mapping["price_at_y_zero"]
        chart_x_min = x0
        chart_x_max = x0 + region_width
        chart_y_min = y0
        chart_y_max = y0 + region_height
        for candle in chart_structure.get("candle_geometry_candidates", [])[:1000]:
            if not isinstance(candle, dict):
                rejected_geometry_count += 1
                continue
            if candle.get("geometry_quality") != "medium_heuristic":
                rejected_geometry_count += 1
                continue
            body = candle.get("body") or {}
            upper = candle.get("upper_wick") or {}
            lower = candle.get("lower_wick") or {}
            try:
                body_x = float(body["x"])
                body_width = float(body["width"])
                body_top = float(body["y"])
                body_bottom = body_top + float(body["height"])
                upper_y = float(upper["y"])
                lower_y = float(lower["y"])
            except (KeyError, TypeError, ValueError):
                rejected_geometry_count += 1
                continue
            candle_x = body_x + body_width / 2
            if (
                body_width <= 0
                or not chart_x_min <= body_x <= body_x + body_width <= chart_x_max
                or not chart_x_min <= candle_x <= chart_x_max
                or not chart_y_min <= upper_y <= body_top <= body_bottom <= lower_y <= chart_y_max
            ):
                rejected_geometry_count += 1
                continue

            high_price = round(slope * upper_y + intercept, 8)
            low_price = round(slope * lower_y + intercept, 8)
            body_top_price = round(slope * body_top + intercept, 8)
            body_bottom_price = round(slope * body_bottom + intercept, 8)
            if not high_price >= body_top_price >= body_bottom_price >= low_price:
                rejected_geometry_count += 1
                continue
            candidates.append(
                {
                    "candle_index": len(candidates),
                    "candle_x_px": round(candle_x, 2),
                    "color_class": candle.get("color_class"),
                    "geometry_quality": candle.get("geometry_quality"),
                    "high_price_candidate": high_price,
                    "low_price_candidate": low_price,
                    "body_top_price_candidate": body_top_price,
                    "body_bottom_price_candidate": body_bottom_price,
                    "partial_ohlc_candidate": {
                        "open": None,
                        "high": high_price,
                        "low": low_price,
                        "close": None,
                    },
                    "source_pixel_y": {
                        "high": upper_y,
                        "low": lower_y,
                        "body_top": body_top,
                        "body_bottom": body_bottom,
                    },
                    "interpretation_status": "unverified_pixel_to_price_candidate",
                    "ohlc_status": "partial_high_low_only_open_close_unknown",
                }
            )

        candidates.sort(key=lambda item: item["candle_x_px"])
        for index, candidate in enumerate(candidates):
            candidate["candle_index"] = index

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
        "rejected_geometry_candidate_count": rejected_geometry_count,
        "interpretation_status": "unverified_pixel_to_price_mapping",
        "limitations": [
            "Only high-confidence numeric OCR words near the right edge of the plot "
            "are axis ticks.",
            "A linear scale is assumed; logarithmic, broken, or non-linear axes are unsupported.",
            "Two ticks permit mapping but cannot validate OCR or scale correctness independently.",
            "Candle geometry may be misclassified; price candidates are not verified OHLC.",
            "Open and close are not inferred without verified candle color "
            "conventions and direction.",
        ],
    }
