"""OpenCV chart-region proposals and reviewable ROI cropping.

The detector is heuristic: candidates require human review and are not proof
of a chart, symbol, timeframe, or market price.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class ChartRegionDetectionUnavailableError(RuntimeError):
    """Raised when OpenCV is not installed."""


class ChartRegionDetectionError(ValueError):
    """Raised when an image or requested crop is invalid."""


def _load_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ChartRegionDetectionUnavailableError(
            "Install OpenCV with: pip install -e '.[video]'"
        ) from exc
    return cv2


def detect_chart_regions(
    image_path: str,
    *,
    max_candidates: int = 5,
    min_area_ratio: float = 0.08,
    max_area_ratio: float = 0.90,
) -> dict[str, Any]:
    """Propose non-full-frame rectangular regions for human review."""
    if not 1 <= max_candidates <= 20:
        raise ValueError("max_candidates must be between 1 and 20.")
    if not 0 < min_area_ratio < max_area_ratio <= 1:
        raise ValueError("Area ratios must satisfy 0 < min < max <= 1.")

    cv2 = _load_cv2()
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ChartRegionDetectionError(f"OpenCV could not decode image: {image_path}")
    height, width = image.shape[:2]
    if height < 64 or width < 64:
        raise ChartRegionDetectionError("Frame must be at least 64x64 pixels.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, width // 24), 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, height // 16)))
    horizontal = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, horizontal_kernel)
    vertical = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, vertical_kernel)
    line_mask = cv2.bitwise_or(horizontal, vertical)
    line_mask = cv2.dilate(
        line_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1
    )

    contours = cv2.findContours(line_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    frame_area = float(width * height)
    candidates: list[dict[str, Any]] = []
    border_tolerance = max(2, round(min(width, height) * 0.002))
    for contour in contours:
        x, y, region_width, region_height = cv2.boundingRect(contour)
        area_ratio = (region_width * region_height) / frame_area
        aspect_ratio = region_width / max(region_height, 1)
        touches_frame = (
            x <= border_tolerance
            or y <= border_tolerance
            or x + region_width >= width - border_tolerance
            or y + region_height >= height - border_tolerance
        )
        if touches_frame or not min_area_ratio <= area_ratio <= max_area_ratio:
            continue
        if region_width < width * 0.25 or region_height < height * 0.2:
            continue
        if not 0.8 <= aspect_ratio <= 8.0:
            continue
        candidates.append(
            {
                "x": int(x),
                "y": int(y),
                "width": int(region_width),
                "height": int(region_height),
                "area_ratio": round(area_ratio, 5),
                "aspect_ratio": round(aspect_ratio, 5),
                "status": "candidate_needs_review",
            }
        )

    candidates.sort(
        key=lambda item: (item["area_ratio"], item["width"], item["height"]),
        reverse=True,
    )
    selected: list[dict[str, Any]] = []
    for candidate in candidates:
        overlaps = False
        for existing in selected:
            left = max(candidate["x"], existing["x"])
            top = max(candidate["y"], existing["y"])
            right = min(
                candidate["x"] + candidate["width"],
                existing["x"] + existing["width"],
            )
            bottom = min(
                candidate["y"] + candidate["height"],
                existing["y"] + existing["height"],
            )
            intersection = max(0, right - left) * max(0, bottom - top)
            smaller_area = min(
                candidate["width"] * candidate["height"],
                existing["width"] * existing["height"],
            )
            if smaller_area and intersection / smaller_area >= 0.8:
                overlaps = True
                break
        if not overlaps:
            selected.append(candidate)
        if len(selected) >= max_candidates:
            break

    return {
        "detector": "opencv_line_geometry_candidate_v2",
        "image_width": int(width),
        "image_height": int(height),
        "candidate_count": len(selected),
        "regions": selected,
        "status": "needs_review" if selected else "no_region_candidate",
        "limitations": [
            "Heuristic line geometry only; no learned chart classifier is used.",
            "Full-frame and frame-border candidates are rejected.",
            "A candidate rectangle is not proof that the region is a trading chart.",
            "Price axis and time axis must be detected and calibrated separately.",
        ],
    }


def crop_chart_region(
    image_path: str,
    region: dict[str, Any],
    output_path: str,
    *,
    padding: int = 8,
) -> dict[str, Any]:
    """Write a padded ROI crop and return its original-frame coordinates."""
    if padding < 0:
        raise ValueError("padding must be non-negative.")
    required = ("x", "y", "width", "height")
    if any(key not in region for key in required):
        raise ChartRegionDetectionError("Region must include x, y, width, and height.")
    try:
        x, y, region_width, region_height = (int(region[key]) for key in required)
    except (TypeError, ValueError) as exc:
        raise ChartRegionDetectionError("Region coordinates must be integers.") from exc
    if x < 0 or y < 0 or region_width <= 0 or region_height <= 0:
        raise ChartRegionDetectionError("Region coordinates and dimensions are invalid.")

    cv2 = _load_cv2()
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ChartRegionDetectionError(f"OpenCV could not decode image: {image_path}")
    image_height, image_width = image.shape[:2]
    left = max(0, x - padding)
    top = max(0, y - padding)
    right = min(image_width, x + region_width + padding)
    bottom = min(image_height, y + region_height + padding)
    if x >= image_width or y >= image_height or right <= left or bottom <= top:
        raise ChartRegionDetectionError("Region falls outside the source image.")

    crop = image[top:bottom, left:right]
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), crop):
        raise ChartRegionDetectionError(f"Could not write ROI crop: {output_path}")
    return {
        "source_image": str(image_path),
        "output_image": str(destination),
        "x": left,
        "y": top,
        "width": right - left,
        "height": bottom - top,
        "coordinate_space": "original_image_pixels",
        "status": "crop_created_needs_review",
    }
