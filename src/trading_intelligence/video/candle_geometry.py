"""Conservative pixel-geometry proposals for colored candlesticks.

This detector intentionally emits pixel coordinates only. It does not infer
timestamps, prices, or verified OHLC values; callers must calibrate both axes
and compare reconstructed values with an independent market-data source.
"""

from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import Any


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


def extract_candle_geometry(
    image_path: str,
    *,
    roi: dict[str, int] | None = None,
    min_height: int = 5,
    max_width: int = 32,
    max_column_gap: int = 2,
    saturation_threshold: int = 45,
    value_threshold: int = 35,
) -> dict[str, Any]:
    """Propose colored candle silhouettes inside an explicit chart ROI.

    The detector works in original-image pixel coordinates. It supports common
    saturated red/green themes, including dark and light backgrounds. Low-
    saturation monochrome candles are intentionally not guessed.
    """
    integer_thresholds = (min_height, max_width, max_column_gap)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in integer_thresholds):
        raise ValueError("Geometry thresholds must be integers.")
    if min_height < 3 or max_width < 1 or max_column_gap < 0:
        raise ValueError("Geometry thresholds must be positive and valid.")
    hsv_thresholds = (saturation_threshold, value_threshold)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in hsv_thresholds):
        raise ValueError("HSV thresholds must be integers.")
    if any(not 0 <= value <= 255 for value in hsv_thresholds):
        raise ValueError("HSV thresholds must be between 0 and 255.")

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
    mask = cv2.inRange(
        hsv,
        (0, saturation_threshold, value_threshold),
        (179, 255, 255),
    )
    # A column must contain at least one saturated pixel. Tiny gaps are bridged
    # only along the x-axis to tolerate antialiasing without merging wide groups.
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
        if group_width > max_width:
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

        body_min_pixels = max(2, ceil(group_width * 0.45))
        body_rows = [
            y for y, count in enumerate(row_counts) if count >= body_min_pixels
        ]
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
        hues = pixels[:, :, 0][mask[top : bottom + 1, left : right + 1] > 0]
        green_ratio = float(((hues >= 35) & (hues <= 95)).mean()) if hues.size else 0.0
        red_ratio = float(((hues <= 12) | (hues >= 168)).mean()) if hues.size else 0.0
        if green_ratio >= 0.65:
            direction = "bullish_color_candidate"
        elif red_ratio >= 0.65:
            direction = "bearish_color_candidate"
        else:
            direction = "unknown_color"

        candidates.append(
            {
                "x_left": x0 + left,
                "x_right": x0 + right,
                "x_center": x0 + (left + right) / 2.0,
                "high_y": y0 + top,
                "low_y": y0 + bottom,
                "body_top_y": y0 + body_top if body_top is not None else None,
                "body_bottom_y": y0 + body_bottom if body_bottom is not None else None,
                "width_px": group_width,
                "height_px": candle_height,
                "direction_candidate": direction,
                "body_status": (
                    "body_candidate" if body_top is not None else "wick_only_or_unresolved"
                ),
                "status": "pixel_geometry_candidate_needs_review",
            }
        )

    candidates.sort(key=lambda item: item["x_center"])
    return {
        "detector": "opencv_hsv_column_geometry_v1",
        "source_image": Path(image_path).name,
        "image_width": image_width,
        "image_height": image_height,
        "roi": {"x": x0, "y": y0, "width": width, "height": height},
        "candidate_count": len(candidates),
        "candles": candidates,
        "coordinate_space": "original_image_pixels",
        "status": "needs_review" if candidates else "no_candle_candidate",
        "interpretation_status": "unverified_pixel_geometry",
        "limitations": [
            "Only saturated colored candle pixels are detected; monochrome candles may be missed.",
            "Indicators, annotations, and other saturated overlays can create false candidates.",
            "Body and wick boundaries are geometric proposals, not exact OHLC values.",
            "Price and time axes require independent calibration.",
            "No candidate is verified until compared with timestamp-aligned broker OHLC data.",
        ],
    }
