"""Conservative horizontal price-level candidates from chart screenshots.

This is a computer-vision proposal stage, not semantic support/resistance
classification. Candidates remain unverified and must never authorize trading.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def _split_probable_gridline_runs(
    candidates: list[dict[str, Any]], *, image_height: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Flag regularly spaced horizontal structures without silently discarding them.

    Four or more similarly spaced levels are a gridline-pattern heuristic.
    These rows are retained in a separate review list because real price levels
    can also be evenly spaced.
    """
    if len(candidates) < 4:
        return candidates, []

    ordered = sorted(candidates, key=lambda item: item["center_y_px"])
    flagged: set[int] = set()
    min_spacing = image_height * 0.03
    max_spacing = image_height * 0.18
    index = 0
    while index <= len(ordered) - 4:
        run_end = index + 3
        spacings = [
            ordered[pos + 1]["center_y_px"] - ordered[pos]["center_y_px"]
            for pos in range(index, run_end)
        ]
        mean_spacing = sum(spacings) / len(spacings)
        if (
            min_spacing <= mean_spacing <= max_spacing
            and (max(spacings) - min(spacings)) <= max(2.0, mean_spacing * 0.12)
        ):
            flagged.update(range(index, run_end + 1))
            # Extend while the next interval remains consistent with this run.
            while run_end + 1 < len(ordered):
                next_spacing = (
                    ordered[run_end + 1]["center_y_px"]
                    - ordered[run_end]["center_y_px"]
                )
                run_spacings = [
                    ordered[pos + 1]["center_y_px"] - ordered[pos]["center_y_px"]
                    for pos in range(index, run_end)
                ]
                run_mean = sum(run_spacings) / len(run_spacings)
                if abs(next_spacing - run_mean) > max(2.0, run_mean * 0.12):
                    break
                run_end += 1
                flagged.add(run_end)
            index = run_end + 1
        else:
            index += 1

    probable_gridlines = []
    retained = []
    for position, candidate in enumerate(ordered):
        if position in flagged:
            probable_gridlines.append(
                {
                    **candidate,
                    "status": "probable_gridline_pattern_requires_review",
                    "suppression_reason": "part_of_regularly_spaced_horizontal_run",
                }
            )
        else:
            retained.append(candidate)
    return retained, probable_gridlines


def _longest_dark_run_ratio(
    image: Any, *, center_y: int, x0: int, x1: int, threshold: int = 150
) -> float:
    """Measure solid dark-pixel continuity around a proposed horizontal line."""
    longest = 0
    for row_y in range(max(0, center_y - 2), min(image.shape[0], center_y + 3)):
        run = 0
        for pixel in image[row_y, x0:x1]:
            if int(pixel) <= threshold:
                run += 1
                longest = max(longest, run)
            else:
                run = 0
    return longest / max(1, x1 - x0)


def detect_horizontal_zone_candidates(
    frame_path: Path,
    *,
    min_line_fraction: float = 0.18,
    cluster_fraction: float = 0.012,
) -> dict[str, Any]:
    """Find repeated horizontal structures inside the chart viewport.

    The right price scale and outer UI margins are excluded. A candidate is
    emitted only when multiple Hough segments support a similar y-level.
    Regularly spaced runs are separated as probable gridline patterns, not
    discarded, because actual price levels can also be evenly spaced.
    """
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Install OpenCV to run chart zone candidate detection."
        ) from exc

    image = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"OpenCV could not decode frame: {frame_path.name}")
    height, width = image.shape[:2]
    if width < 100 or height < 100:
        return {
            "status": "insufficient_image_size",
            "candidate_count": 0,
            "candidates": [],
            "probable_gridline_count": 0,
            "probable_gridlines": [],
            "probable_overlay_count": 0,
            "probable_overlays": [],
            "interpretation_status": "unverified_cv_candidates",
        }

    x0, x1 = int(width * 0.03), int(width * 0.94)
    # Exclude the TradingView top toolbar and the persistent video lower-third.
    y0, y1 = int(height * 0.10), int(height * 0.88)
    roi = image[y0:y1, x0:x1]
    edges = cv2.Canny(roi, 60, 160, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=math.pi / 180,
        threshold=max(25, int((x1 - x0) * 0.08)),
        minLineLength=max(15, int((x1 - x0) * min(min_line_fraction, 0.07))),
        maxLineGap=max(3, int((x1 - x0) * 0.01)),
    )

    horizontal: list[dict[str, float]] = []
    if lines is not None:
        for entry in lines[:, 0, :]:
            ax, ay, bx, by = (int(value) for value in entry)
            dx, dy = bx - ax, by - ay
            length = math.hypot(dx, dy)
            angle = abs(math.degrees(math.atan2(dy, dx)))
            angle = min(angle, abs(180.0 - angle))
            if angle > 2.5:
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
        if groups and abs(
            line["y"] - sum(value["y"] for value in groups[-1]) / len(groups[-1])
        ) <= tolerance:
            groups[-1].append(line)
        else:
            groups.append([line])

    candidates = []
    probable_overlays = []
    dashed_like_group_count = 0
    for group in groups:
        if len(group) < 2:
            continue
        y = sum(item["y"] for item in group) / len(group)
        intervals = sorted((item["x1"], item["x2"]) for item in group)
        merged: list[list[float]] = []
        for start, end in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        covered_length = sum(end - start for start, end in merged)
        span = max(item["x2"] for item in group) - min(item["x1"] for item in group)
        ink_coverage_ratio = covered_length / max(1.0, span)
        coverage_ratio = span / max(1, x1 - x0)
        min_contiguous_length = (x1 - x0) * min_line_fraction
        longest_contiguous_run = max(
            (end - start for start, end in merged), default=0.0
        )
        # Dotted/crosshair lines can produce many short Hough fragments whose
        # combined span looks long. Require at least one genuinely long,
        # contiguous run before promoting a group to a price-level candidate.
        if (
            longest_contiguous_run < min_contiguous_length
            or coverage_ratio < 0.07
            or ink_coverage_ratio < 0.55
        ):
            dashed_like_group_count += 1
            continue
        confidence = min(0.65, 0.25 + 0.2 * min(len(group), 3) + 0.2 * coverage_ratio)
        continuity_ratio = _longest_dark_run_ratio(
            image, center_y=round(y), x0=x0, x1=x1
        )
        candidate = {
            "candidate_id": len(candidates) + len(probable_overlays) + 1,
            "kind": "horizontal_price_level_candidate",
            "center_y_px": round(y, 2),
            "center_y_normalized": round(y / height, 6),
            "band_top_normalized": round(max(0, y - tolerance) / height, 6),
            "band_bottom_normalized": round(min(height, y + tolerance) / height, 6),
            "supporting_segment_count": len(group),
            "horizontal_coverage_ratio": round(coverage_ratio, 4),
            "ink_coverage_ratio": round(ink_coverage_ratio, 4),
            "pixel_continuity_ratio": round(continuity_ratio, 4),
            "confidence": round(confidence, 4),
            "status": "requires_visual_review",
        }
        # Hough can join dotted current-price/crosshair/grid lines into long
        # spans. Keep these visible for review, but do not promote them as
        # zone candidates unless the source pixels contain a substantial solid run.
        if continuity_ratio < 0.30:
            probable_overlays.append(
                {
                    **candidate,
                    "status": "probable_overlay_or_gridline_requires_review",
                    "suppression_reason": "insufficient_solid_pixel_continuity",
                }
            )
        else:
            candidates.append(candidate)

    candidates, probable_gridlines = _split_probable_gridline_runs(
        candidates, image_height=height
    )
    return {
        "status": "candidates_found" if candidates else "no_candidates",
        "candidate_count": len(candidates),
        "candidates": candidates,
        "probable_gridline_count": len(probable_gridlines),
        "probable_gridlines": probable_gridlines,
        "probable_overlay_count": len(probable_overlays),
        "probable_overlays": probable_overlays,
        "dashed_like_group_count": dashed_like_group_count,
        "viewport": {
            "x_min_normalized": round(x0 / width, 4),
            "x_max_normalized": round(x1 / width, 4),
            "y_min_normalized": round(y0 / height, 4),
            "y_max_normalized": round(y1 / height, 4),
        },
        "detector": "opencv_canny_hough_horizontal_v3",
        "interpretation_status": "unverified_cv_candidates",
        "limitations": [
            (
                "Low-continuity dotted structures are separated as probable "
                "overlays/gridlines; the heuristic may also demote faint true levels."
            ),
            "Solid chart annotations remain candidates and still need visual review.",
            (
                "Regular spacing is only a gridline heuristic; true price levels "
                "may also be regular."
            ),
            (
                "Irregular gridlines and UI separators may still be detected "
                "as candidates."
            ),
            "This detector does not classify support, resistance, supply, or demand.",
            (
                "No price value is assigned without independently verified "
                "axis calibration."
            ),
            (
                "Candidates and probable gridlines require human visual review "
                "and market-data corroboration."
            ),
        ],
    }
