"""Conservative horizontal price-level candidates from chart screenshots.

This is a computer-vision proposal stage, not semantic support/resistance
classification. Candidates remain unverified and must never authorize trading.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def detect_horizontal_zone_candidates(
    frame_path: Path,
    *,
    min_line_fraction: float = 0.18,
    cluster_fraction: float = 0.012,
) -> dict[str, Any]:
    """Find repeated horizontal structures inside the chart viewport.

    The right price scale and outer UI margins are excluded. A candidate is
    emitted only when multiple Hough segments support a similar y-level.
    """
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install OpenCV to run chart zone candidate detection.") from exc

    image = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"OpenCV could not decode frame: {frame_path.name}")
    height, width = image.shape[:2]
    if width < 100 or height < 100:
        return {
            "status": "insufficient_image_size",
            "candidate_count": 0,
            "candidates": [],
            "interpretation_status": "unverified_cv_candidates",
        }

    x0, x1 = int(width * 0.05), int(width * 0.88)
    y0, y1 = int(height * 0.08), int(height * 0.92)
    roi = image[y0:y1, x0:x1]
    edges = cv2.Canny(roi, 60, 160, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=math.pi / 180,
        threshold=max(25, int((x1 - x0) * 0.08)),
        minLineLength=max(20, int((x1 - x0) * min_line_fraction)),
        maxLineGap=max(4, int((x1 - x0) * 0.015)),
    )

    horizontal: list[dict[str, float]] = []
    if lines is not None:
        for entry in lines[:, 0, :]:
            ax, ay, bx, by = (int(value) for value in entry)
            dx, dy = bx - ax, by - ay
            length = math.hypot(dx, dy)
            angle = abs(math.degrees(math.atan2(dy, dx)))
            angle = min(angle, abs(180.0 - angle))
            if length < (x1 - x0) * min_line_fraction or angle > 2.5:
                continue
            horizontal.append(
                {
                    "y": (ay + by) / 2 + y0,
                    "x1": ax + x0,
                    "x2": bx + x0,
                    "length": length,
                }
            )

    horizontal.sort(key=lambda item: item["y"])
    groups: list[list[dict[str, float]]] = []
    tolerance = max(3.0, height * cluster_fraction)
    for line in horizontal:
        if groups and abs(line["y"] - sum(v["y"] for v in groups[-1]) / len(groups[-1])) <= tolerance:
            groups[-1].append(line)
        else:
            groups.append([line])

    candidates = []
    for group in groups:
        if len(group) < 2:
            continue
        y = sum(item["y"] for item in group) / len(group)
        coverage = min(1.0, max(item["x2"] for item in group) - min(item["x1"] for item in group))
        coverage_ratio = coverage / max(1, x1 - x0)
        confidence = min(0.65, 0.25 + 0.2 * min(len(group), 3) + 0.2 * coverage_ratio)
        candidates.append(
            {
                "candidate_id": len(candidates) + 1,
                "kind": "horizontal_price_level_candidate",
                "center_y_px": round(y, 2),
                "center_y_normalized": round(y / height, 6),
                "band_top_normalized": round(max(0, y - tolerance) / height, 6),
                "band_bottom_normalized": round(min(height, y + tolerance) / height, 6),
                "supporting_segment_count": len(group),
                "horizontal_coverage_ratio": round(coverage_ratio, 4),
                "confidence": round(confidence, 4),
                "status": "requires_visual_review",
            }
        )

    return {
        "status": "candidates_found" if candidates else "no_candidates",
        "candidate_count": len(candidates),
        "candidates": candidates,
        "viewport": {
            "x_min_normalized": round(x0 / width, 4),
            "x_max_normalized": round(x1 / width, 4),
            "y_min_normalized": round(y0 / height, 4),
            "y_max_normalized": round(y1 / height, 4),
        },
        "detector": "opencv_canny_hough_horizontal_v1",
        "interpretation_status": "unverified_cv_candidates",
        "limitations": [
            "Horizontal gridlines can be mistaken for price-level candidates.",
            "This detector does not classify support, resistance, supply, or demand.",
            "No price value is assigned without independently verified axis calibration.",
            "Candidates require human visual review and market-data corroboration.",
        ],
    }
