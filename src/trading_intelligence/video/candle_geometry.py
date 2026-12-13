"""Reviewable candlestick pixel geometry for colored and monochrome chart themes.

Outputs remain pixel candidates. Prices/timestamps require independent axis
calibration, and OHLC must be compared against timestamp-aligned broker history.
"""

from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import Any

import numpy as np


class CandleGeometryUnavailableError(RuntimeError):
    """Raised when the optional OpenCV dependency is unavailable."""


class CandleGeometryError(ValueError):
    """Raised when an image or chart ROI is invalid."""


def _load_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise CandleGeometryUnavailableError(
            "Install OpenCV with: pip install -e '.[video]'"
        ) from exc
    return cv2




def _sample_local_background_bgr(
    image_bgr: np.ndarray,
    left: int,
    right: int,
    body_top: int,
    body_bottom: int,
    *,
    sample_width: int = 8,
    fallback_bgr: tuple[int, int, int],
) -> tuple[int, int, int]:
    """Sample the candle's immediate left/right background at body height."""
    height, width = image_bgr.shape[:2]
    y0 = max(0, min(height, body_top))
    y1 = max(y0, min(height, body_bottom + 1))
    bands = []
    left0, left1 = max(0, left - sample_width), max(0, left)
    right0, right1 = min(width, right + 1), min(width, right + 1 + sample_width)
    if y1 > y0 and left1 > left0:
        bands.append(image_bgr[y0:y1, left0:left1].reshape(-1, 3))
    if y1 > y0 and right1 > right0:
        bands.append(image_bgr[y0:y1, right0:right1].reshape(-1, 3))
    bands = [band for band in bands if band.size]
    if not bands:
        return fallback_bgr
    samples = np.concatenate(bands, axis=0)
    median = np.median(samples, axis=0)
    return tuple(int(round(value)) for value in median)



def classify_candle_direction_theme_agnostic(
    body_bgr_patch: np.ndarray,
    chart_bg_bgr: tuple[int, int, int],
) -> int:
    """Return +1 bullish, -1 bearish, or 0 when body direction is ambiguous."""
    if not isinstance(body_bgr_patch, np.ndarray) or body_bgr_patch.size == 0:
        return 0
    if body_bgr_patch.ndim != 3 or body_bgr_patch.shape[2] != 3:
        return 0
    if len(chart_bg_bgr) != 3:
        return 0

    mean_bgr = np.mean(body_bgr_patch.reshape(-1, 3), axis=0)
    b, g, r = (float(value) for value in mean_bgr)
    bg_b, bg_g, bg_r = (float(value) for value in chart_bg_bgr)

    # Recognize clearly dominant green/red bodies; leave blue/yellow/etc. unknown.
    if g - r > 18 and g > b + 5:
        return 1
    if r - g > 18 and r > b + 5:
        return -1

    bg_luma = 0.114 * bg_b + 0.587 * bg_g + 0.299 * bg_r
    body_luma = 0.114 * b + 0.587 * g + 0.299 * r

    if max(b, g, r) - min(b, g, r) > 45:
        return 0
    contrast = bg_luma - body_luma

    # Require visible contrast so hollow outlines and near-background pixels abstain.
    if bg_luma > 128:
        if contrast >= 55:
            return -1
        if 8 <= contrast < 55:
            return 1
    else:
        if contrast <= -55:
            return 1
        if contrast >= 55:
            return -1
    return 0


def extract_candle_geometry(
    image_path: str,
    *,
    roi: dict[str, int] | None = None,
    min_height: int = 5,
    min_width: int = 3,
    max_width: int = 32,
    max_column_gap: int = 2,
    saturation_threshold: int = 45,
    value_threshold: int = 35,
    include_monochrome: bool = True,
) -> dict[str, Any]:
    """Propose candle silhouettes, including hollow/outline monochrome candles.

    Monochrome segmentation uses Otsu contrast against the ROI border median.
    It is deliberately conservative and should be run on a plot-area ROI;
    gridlines/overlays can still create false positives.
    """
    integer_thresholds = (min_height, min_width, max_width, max_column_gap)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in integer_thresholds):
        raise ValueError("Geometry thresholds must be integers.")
    if min_height < 3 or min_width < 2 or max_width < min_width or max_column_gap < 0:
        raise ValueError("Geometry thresholds must be positive and valid.")
    hsv_thresholds = (saturation_threshold, value_threshold)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in hsv_thresholds):
        raise ValueError("HSV thresholds must be integers.")
    if saturation_threshold < 1 or any(not 0 <= value <= 255 for value in hsv_thresholds):
        raise ValueError("HSV thresholds must be valid values between 0 and 255.")
    if not isinstance(include_monochrome, bool):
        raise ValueError("include_monochrome must be boolean.")

    cv2 = _load_cv2()
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise CandleGeometryError(f"OpenCV could not decode image: {image_path}")
    image_height, image_width = image.shape[:2]
    if image_width < 16 or image_height < 16:
        raise CandleGeometryError("Image must be at least 16x16 pixels.")

    if roi is None:
        x0, y0, width, height = 0, 0, image_width, image_height
    else:
        try:
            x0, y0, width, height = (roi[key] for key in ("x", "y", "width", "height"))
        except (KeyError, TypeError) as exc:
            raise CandleGeometryError("ROI requires x, y, width, and height.") from exc
        coordinates = (x0, y0, width, height)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in coordinates):
            raise CandleGeometryError("ROI coordinates and dimensions must be integers.")
        if x0 < 0 or y0 < 0 or width <= 0 or height <= 0:
            raise CandleGeometryError("ROI coordinates and dimensions are invalid.")
        if x0 + width > image_width or y0 + height > image_height:
            raise CandleGeometryError("ROI falls outside the source image.")

    crop = image[y0 : y0 + height, x0 : x0 + width]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    color_mask = cv2.inRange(hsv, (0, saturation_threshold, value_threshold), (179, 255, 255))
    mask = color_mask.copy()
    monochrome_pixels = 0
    if include_monochrome:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        border = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
        background_level = float(np.median(border))
        threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        neutral = cv2.inRange(hsv, (0, 0, 0), (179, saturation_threshold - 1, 255))
        if background_level > threshold:
            contrast_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)[1]
            light_neutral = cv2.inRange(
                gray,
                max(0, int(threshold)),
                max(0, int(background_level - 8)),
            )
            contrast_mask = cv2.bitwise_or(contrast_mask, light_neutral)
        else:
            contrast_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
        monochrome_mask = cv2.bitwise_and(contrast_mask, neutral)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, width // 24), 1))
        horizontal_lines = cv2.morphologyEx(monochrome_mask, cv2.MORPH_OPEN, horizontal_kernel)
        monochrome_mask = cv2.subtract(monochrome_mask, horizontal_lines)
        monochrome_pixels = cv2.countNonZero(monochrome_mask)
        mask = cv2.bitwise_or(mask, monochrome_mask)

    active_columns = (cv2.countNonZero(mask[:, x : x + 1]) > 0 for x in range(width))
    columns = [index for index, active in enumerate(active_columns) if active]
    groups: list[list[int]] = []
    for column in columns:
        if groups and column - groups[-1][-1] <= max_column_gap + 1:
            groups[-1].append(column)
        else:
            groups.append([column])

    candidates: list[dict[str, Any]] = []
    for group in groups:
        left, right = group[0], group[-1]
        group_width = right - left + 1
        if not min_width <= group_width <= max_width:
            continue
        submask = mask[:, left : right + 1]
        row_counts = [cv2.countNonZero(submask[y : y + 1, :]) for y in range(height)]
        occupied_rows = [y for y, count in enumerate(row_counts) if count > 0]
        if not occupied_rows:
            continue
        top, bottom = occupied_rows[0], occupied_rows[-1]
        candle_height = bottom - top + 1
        if candle_height < min_height:
            continue

        # Outline/hollow bodies occupy fewer pixels per row than filled bodies.
        body_min_pixels = max(2, ceil(group_width * 0.25))
        body_rows = [y for y, count in enumerate(row_counts) if count >= body_min_pixels]
        body_runs: list[list[int]] = []
        for row in body_rows:
            if body_runs and row == body_runs[-1][-1] + 1:
                body_runs[-1].append(row)
            else:
                body_runs.append([row])
        body_run = max(body_runs, key=len) if body_runs else []
        body_top = body_run[0] if len(body_run) >= 2 else None
        body_bottom = body_run[-1] if len(body_run) >= 2 else None

        pixels = hsv[top : bottom + 1, left : right + 1]
        local_color_mask = color_mask[top : bottom + 1, left : right + 1]
        hues = pixels[:, :, 0][local_color_mask > 0]
        green_ratio = float(((hues >= 35) & (hues <= 95)).mean()) if hues.size else 0.0
        red_ratio = float(((hues <= 12) | (hues >= 168)).mean()) if hues.size else 0.0
        if green_ratio >= 0.65:
            direction = "bullish_color_candidate"
            pixel_class = "saturated_green"
        elif red_ratio >= 0.65:
            direction = "bearish_color_candidate"
            pixel_class = "saturated_red"
        elif hues.size:
            direction = "unknown_color"
            pixel_class = "other_saturated_color"
        else:
            direction = "unknown_color"
            pixel_class = "monochrome"

        body_detected = body_top is not None
        # For neutral monochrome candles, compare the body luminance with
        # nearby chart background. Only classify when contrast is decisive;
        # hollow/white bodies on white backgrounds remain unresolved.
        luminance_direction = "unknown_color"
        body_luminance = None
        background_luminance = background_level
        if body_detected:
            body_patch = crop[body_top:body_bottom + 1, left:right + 1]
            body_region = gray[body_top:body_bottom + 1, left:right + 1]
            if body_region.size:
                body_luminance = float(np.median(body_region))
                local_background_bgr = _sample_local_background_bgr(
                    crop,
                    left,
                    right,
                    body_top,
                    body_bottom,
                    sample_width=8,
                    fallback_bgr=(int(background_level),) * 3,
                )
                local_background_gray = cv2.cvtColor(
                    np.uint8([[local_background_bgr]]), cv2.COLOR_BGR2GRAY
                )[0, 0]
                background_luminance = float(local_background_gray)
                hollow_monochrome = False
                if not hues.size:
                    near_background = (
                        np.abs(body_region.astype(np.float32) - background_luminance)
                        <= 12
                    )
                    hollow_monochrome = float(np.mean(near_background)) >= 0.25
                if (
                    not hues.size
                    and hollow_monochrome
                ):
                    direction_value = 0
                else:
                    direction_value = classify_candle_direction_theme_agnostic(
                        body_patch,
                        local_background_bgr,
                    )
                if direction_value == -1:
                    luminance_direction = (
                        "bearish_monochrome_candidate" if not hues.size
                        else "bearish_color_candidate"
                    )
                elif direction_value == 1:
                    luminance_direction = (
                        "bullish_monochrome_candidate" if not hues.size
                        else "bullish_color_candidate"
                    )

        confidence = 0.55 if body_detected else 0.30
        if luminance_direction != "unknown_color":
            confidence += 0.05
        if candle_height >= group_width * 1.5:
            confidence += 0.10
        candidates.append(
            {
                "x_left": x0 + left,
                "x_right": x0 + right,
                "x_center": round(x0 + (left + right) / 2.0),
                "high_y": y0 + top,
                "low_y": y0 + bottom,
                "body_top_y": y0 + body_top if body_detected else None,
                "body_bottom_y": y0 + body_bottom if body_detected else None,
                "width_px": group_width,
                "height_px": candle_height,
                "pixel_class": pixel_class,
                "direction_candidate": (
                    luminance_direction if direction == "unknown_color" else direction
                ),
                "body_luminance_median": (
                    round(body_luminance, 2) if body_luminance is not None else None
                ),
                "background_luminance_median": round(background_luminance, 2),
                "body_status": "body_candidate" if body_detected else "wick_only_or_unresolved",
                "geometry_confidence_heuristic": round(min(confidence, 0.85), 3),
                "status": "pixel_geometry_candidate_needs_review",
            }
        )

    candidates.sort(key=lambda item: item["x_center"])
    return {
        "detector": "opencv_hsv_otsu_local_background_theme_agnostic_geometry_v5",
        "source_image": Path(image_path).name,
        "image_width": image_width,
        "image_height": image_height,
        "roi": {"x": x0, "y": y0, "width": width, "height": height},
        "candidate_count": len(candidates),
        "candles": candidates,
        "coordinate_space": "original_image_pixels",
        "monochrome_enabled": include_monochrome,
        "monochrome_pixel_count": monochrome_pixels,
        "status": "needs_review" if candidates else "no_candle_candidate",
        "interpretation_status": "unverified_pixel_geometry",
        "limitations": [
            (
                "Otsu monochrome segmentation can include gridlines and annotations; "
                "use a plot-area ROI."
            ),
            (
                "Hollow/outline bodies may be unresolved when their edges are "
                "thinner than the configured threshold."
            ),
            "Indicators, annotations, and saturated overlays can create false candidates.",
            "Geometry confidence is a heuristic score, not a calibrated probability.",
            (
                "Price/time axes require independent calibration; no candidate is "
                "verified until MT5 comparison."
            ),
        ],
    }
