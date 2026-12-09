"""OpenCV chart-region candidate detector.

This heuristic detector proposes rectangular chart regions for human review. It
does not classify a region as a trading chart and does not infer symbol/time.
"""

from __future__ import annotations

from typing import Any


class ChartRegionDetectionUnavailableError(RuntimeError):
    """Raised when OpenCV is not installed."""


class ChartRegionDetectionError(ValueError):
    """Raised when an image cannot be decoded."""


def detect_chart_regions(image_path: str, *, max_candidates: int = 5) -> dict[str, Any]:
    if not 1 <= max_candidates <= 20:
        raise ValueError("max_candidates must be between 1 and 20.")
    try:
        import cv2
    except ImportError as exc:
        raise ChartRegionDetectionUnavailableError(
            "Install OpenCV with: pip install -e '.[video]'"
        ) from exc

    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ChartRegionDetectionError(f"OpenCV could not decode image: {image_path}")
    height, width = image.shape[:2]
    if height < 64 or width < 64:
        raise ChartRegionDetectionError("Frame must be at least 64x64 pixels.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(20, width // 24), 1)
    )
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(20, height // 16))
    )
    horizontal = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, horizontal_kernel)
    vertical = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, vertical_kernel)
    line_mask = cv2.bitwise_or(horizontal, vertical)
    line_mask = cv2.dilate(
        line_mask,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )

    contours_result = cv2.findContours(
        line_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = contours_result[-2]
    frame_area = float(width * height)
    candidates = []
    for contour in contours:
        x, y, region_width, region_height = cv2.boundingRect(contour)
        area_ratio = (region_width * region_height) / frame_area
        aspect_ratio = region_width / max(region_height, 1)
        if area_ratio < 0.08 or region_width < width * 0.25 or region_height < height * 0.2:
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
    # Suppress highly overlapping duplicates from nested line contours.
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
        "detector": "opencv_line_geometry_candidate_v1",
        "image_width": int(width),
        "image_height": int(height),
        "candidate_count": len(selected),
        "regions": selected,
        "status": "needs_review" if selected else "no_region_candidate",
        "limitations": [
            "Heuristic line geometry only; no learned chart classifier is used.",
            "A candidate rectangle is not proof that the region is a trading chart.",
            "Price axis and time axis must be detected and calibrated separately.",
        ],
    }
