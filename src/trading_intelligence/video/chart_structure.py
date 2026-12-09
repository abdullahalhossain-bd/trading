from pathlib import Path
from typing import Any


class ChartStructureUnavailableError(RuntimeError):
    """Raised when OpenCV is not installed."""


class ChartStructureFrameError(RuntimeError):
    """Raised when a chart frame cannot be decoded."""


def analyze_chart_structure(frame_path: Path) -> dict[str, Any]:
    """Return conservative pixel-level chart-region, candle-color, and line candidates.

    Coordinates are image pixels, not prices. Results are visual observations only.
    """
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise ChartStructureUnavailableError(
            "Install chart vision dependencies with: pip install -e '.[video]'"
        ) from exc

    image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ChartStructureFrameError(f"OpenCV could not decode frame: {frame_path.name}")
    height, width = image.shape[:2]
    if height < 40 or width < 80:
        raise ChartStructureFrameError("Frame is too small for chart structure analysis.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    raw_lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(30, width // 20),
        minLineLength=max(30, width // 12),
        maxLineGap=8,
    )
    lines = []
    if raw_lines is not None:
        for line in raw_lines[:300]:
            x1, y1, x2, y2 = (int(v) for v in line[0])
            dx, dy = x2 - x1, y2 - y1
            length = float((dx * dx + dy * dy) ** 0.5)
            angle = float(np.degrees(np.arctan2(dy, dx)))
            if abs(angle) <= 5:
                kind = "horizontal_line_candidate"
            elif 8 <= abs(angle) <= 80:
                kind = "diagonal_line_candidate"
            else:
                kind = "other_line_candidate"
            if kind != "other_line_candidate":
                lines.append(
                    {
                        "kind": kind,
                        "start": {"x": x1, "y": y1},
                        "end": {"x": x2, "y": y2},
                        "length_px": round(length, 2),
                        "angle_degrees": round(angle, 2),
                    }
                )
    lines.sort(key=lambda item: item["length_px"], reverse=True)

    # Several long horizontal structures with a shared span are required.
    # One isolated support/resistance line is not enough to define a plot area.
    horizontal = [
        line
        for line in lines
        if abs(line["angle_degrees"]) <= 2.5 and line["length_px"] >= width * 0.30
    ]
    rows = []
    for line in sorted(horizontal, key=lambda item: item["start"]["y"]):
        y = round((line["start"]["y"] + line["end"]["y"]) / 2)
        if rows and abs(y - rows[-1]["y"]) <= max(3, height // 120):
            rows[-1]["segments"].append(line)
        else:
            rows.append({"y": y, "segments": [line]})

    chart_region = None
    if len(rows) >= 3:
        left_edges = [min(s["start"]["x"], s["end"]["x"]) for row in rows for s in row["segments"]]
        right_edges = [max(s["start"]["x"], s["end"]["x"]) for row in rows for s in row["segments"]]
        x0 = int(np.percentile(left_edges, 10))
        x1 = int(np.percentile(right_edges, 90))
        y0, y1 = rows[0]["y"], rows[-1]["y"]
        if x1 - x0 >= width * 0.45 and y1 - y0 >= height * 0.15:
            chart_region = {
                "bbox": {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0},
                "method": "long_horizontal_gridline_envelope_v1",
                "supporting_gridline_rows": len(rows),
                "interpretation_status": "unverified_chart_region_candidate",
                "confidence": "heuristic_candidate",
            }

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red_a = cv2.inRange(hsv, np.array([0, 55, 45]), np.array([12, 255, 255]))
    red_b = cv2.inRange(hsv, np.array([168, 55, 45]), np.array([180, 255, 255]))
    green = cv2.inRange(hsv, np.array([30, 35, 35]), np.array([100, 255, 255]))
    masks = {
        "bullish_color_candidate": green,
        "bearish_color_candidate": cv2.bitwise_or(red_a, red_b),
    }

    roi = (
        chart_region["bbox"]
        if chart_region
        else {
            "x": 0,
            "y": 0,
            "width": width,
            "height": height,
        }
    )
    roi_mask = np.zeros((height, width), dtype=np.uint8)
    roi_mask[roi["y"] : roi["y"] + roi["height"], roi["x"] : roi["x"] + roi["width"]] = 255

    components = []
    for color_class, mask in masks.items():
        mask = cv2.bitwise_and(mask, roi_mask)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for index in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[index])
            if area < 5 or h < 3 or w > max(40, int(width * 0.08)):
                continue
            if h > int(height * 0.80):
                continue
            components.append(
                {
                    "color_class": color_class,
                    "bbox": {"x": x, "y": y, "width": w, "height": h},
                    "center": {
                        "x": round(float(centroids[index][0]), 2),
                        "y": round(float(centroids[index][1]), 2),
                    },
                    "pixel_area": area,
                    "shape_ratio": round(h / max(w, 1), 3),
                }
            )
    components.sort(key=lambda item: (item["center"]["x"], item["center"]["y"]))

    # Separate dense candle bodies from thin upper/lower wick pixels within each
    # connected color component. This is a geometry heuristic, not OHLC recovery.
    candle_geometry = []
    candle_geometry_rejected = []
    max_body_width = max(18, int(round(width * 0.04)))
    for component in components:
        box = component["bbox"]
        x0, y0 = box["x"], box["y"]
        x1, y1 = x0 + box["width"], y0 + box["height"]
        local = masks[component["color_class"]][y0:y1, x0:x1]
        row_counts = np.count_nonzero(local, axis=1)
        max_row = int(row_counts.max()) if row_counts.size else 0
        body_threshold = max(2, int(np.ceil(max_row * 0.55)))
        body_rows = np.flatnonzero(row_counts >= body_threshold)
        if body_rows.size < 1:
            continue
        body_top_local, body_bottom_local = int(body_rows[0]), int(body_rows[-1])
        body_pixels = np.argwhere(local[body_top_local : body_bottom_local + 1] > 0)
        if body_pixels.size == 0:
            continue
        body_x0 = int(body_pixels[:, 1].min()) + x0
        body_x1 = int(body_pixels[:, 1].max()) + x0 + 1
        body_y0 = body_top_local + y0
        body_y1 = body_bottom_local + y0 + 1
        if body_x1 - body_x0 < 2:
            continue

        # A wick is counted only when pixels connect continuously to the body
        # along a column inside the detected body width. This rejects many
        # disconnected chart overlays that merely extend the component bbox.
        body_left_local = max(0, body_x0 - x0)
        body_right_local = min(local.shape[1], body_x1 - x0)
        upper_length = 0
        lower_length = 0
        for column in range(body_left_local, body_right_local):
            upper_run = 0
            for row in range(body_top_local - 1, -1, -1):
                if local[row, column] == 0:
                    break
                upper_run += 1
            lower_run = 0
            for row in range(body_bottom_local + 1, local.shape[0]):
                if local[row, column] == 0:
                    break
                lower_run += 1
            upper_length = max(upper_length, upper_run)
            lower_length = max(lower_length, lower_run)

        body_region = local[
            body_top_local : body_bottom_local + 1,
            body_left_local:body_right_local,
        ]
        body_area = max(1, body_region.size)
        body_fill_ratio = float(np.count_nonzero(body_region) / body_area)
        body_width = body_x1 - body_x0
        body_height = body_y1 - body_y0
        border_pixels = (
            int(np.count_nonzero(body_region[0, :]))
            + int(np.count_nonzero(body_region[-1, :]))
            + int(np.count_nonzero(body_region[1:-1, 0]))
            + int(np.count_nonzero(body_region[1:-1, -1]))
        )
        border_slots = max(1, 2 * body_width + 2 * body_height - 4)
        border_occupancy = min(1.0, border_pixels / border_slots)
        component_fill_ratio = component["pixel_area"] / max(
            1, box["width"] * box["height"]
        )
        hollow_body_candidate = (
            body_height >= 2
            and body_width >= 3
            and body_fill_ratio < 0.75
            and border_occupancy >= 0.65
            and component_fill_ratio < 0.45
        )
        small_body_candidate = body_height < 3 and body_width <= max_body_width
        full_range_height = max(1, y1 - y0)
        upper_wick_ratio = upper_length / full_range_height
        lower_wick_ratio = lower_length / full_range_height
        body_to_range_ratio = body_height / full_range_height
        total_wick_ratio = (upper_length + lower_length) / full_range_height
        validation_reasons = []
        if body_width > max_body_width:
            validation_reasons.append("body_width_exceeds_candle_limit")
        if body_fill_ratio < 0.55 and not hollow_body_candidate:
            validation_reasons.append("body_fill_below_minimum")
        if (
            body_height / max(body_width, 1) < 0.25
            and not small_body_candidate
            and not hollow_body_candidate
        ):
            validation_reasons.append("body_shape_too_flat_for_candle")

        if validation_reasons:
            candle_geometry_rejected.append(
                {
                    "color_class": component["color_class"],
                    "bbox": box,
                    "body_bbox": {
                        "x": body_x0,
                        "y": body_y0,
                        "width": body_width,
                        "height": body_height,
                    },
                    "rejection_reasons": validation_reasons,
                    "interpretation_status": "rejected_heuristic_candidate",
                }
            )
            continue

        geometry_quality = (
            "low_heuristic"
            if small_body_candidate or hollow_body_candidate
            else "medium_heuristic"
        )
        candle_geometry.append(
            {
                "color_class": component["color_class"],
                "body": {
                    "x": body_x0,
                    "y": body_y0,
                    "width": body_width,
                    "height": body_height,
                    "fill_ratio": round(body_fill_ratio, 3),
                    "style_candidate": (
                        "hollow_outline_candidate"
                        if hollow_body_candidate
                        else "small_body_candidate"
                        if small_body_candidate
                        else "filled_body_candidate"
                    ),
                    "border_occupancy": round(border_occupancy, 3),
                    "component_fill_ratio": round(component_fill_ratio, 3),
                },
                "upper_wick": {
                    "x": round((body_x0 + body_x1 - 1) / 2, 2),
                    "y": body_y0 - upper_length,
                    "length_px": upper_length,
                },
                "lower_wick": {
                    "x": round((body_x0 + body_x1 - 1) / 2, 2),
                    "y": body_y1,
                    "length_px": lower_length,
                },
                "full_candle_bbox": box,
                "shape_metrics": {
                    "full_range_height_px": full_range_height,
                    "body_to_range_ratio": round(body_to_range_ratio, 4),
                    "upper_wick_ratio": round(upper_wick_ratio, 4),
                    "lower_wick_ratio": round(lower_wick_ratio, 4),
                    "total_wick_ratio": round(total_wick_ratio, 4),
                    "body_fill_ratio": round(body_fill_ratio, 4),
                },
                "geometry_quality": geometry_quality,
                "validation_status": (
                    "accepted_low_quality_review"
                    if geometry_quality == "low_heuristic"
                    else "passed_heuristic_filters"
                ),
                "separation_status": (
                    "body_and_connected_wick_candidates"
                    if upper_length or lower_length
                    else "body_candidate_wick_not_visible"
                ),
                "interpretation_status": "unverified_pixel_geometry",
            }
        )

    return {
        "frame": frame_path.name,
        "image_width": width,
        "image_height": height,
        "detector": "opencv_connected_wick_geometry_v3",
        "chart_region_candidate": chart_region,
        "candle_search_scope": (
            "chart_region_candidate" if chart_region else "full_frame_fallback"
        ),
        "candle_component_candidates": components[:1000],
        "candle_geometry_candidates": candle_geometry[:1000],
        "candle_geometry_rejected_candidates": candle_geometry_rejected[:1000],
        "line_candidates": lines[:100],
        "counts": {
            "color_components": len(components),
            "candle_geometry_candidates": len(candle_geometry),
            "candle_geometry_rejected": len(candle_geometry_rejected),
            "upper_wicks_detected": sum(c["upper_wick"]["length_px"] > 0 for c in candle_geometry),
            "lower_wicks_detected": sum(c["lower_wick"]["length_px"] > 0 for c in candle_geometry),
            "bullish_color_components": sum(
                c["color_class"] == "bullish_color_candidate" for c in components
            ),
            "bearish_color_components": sum(
                c["color_class"] == "bearish_color_candidate" for c in components
            ),
            "horizontal_lines": sum(line["kind"] == "horizontal_line_candidate" for line in lines),
            "diagonal_lines": sum(line["kind"] == "diagonal_line_candidate" for line in lines),
        },
        "interpretation_status": "unverified_pixel_geometry",
        "limitations": [
            "Geometry candidates pass conservative body-width, body-height, fill-density, "
            "and body-shape filters; rejected candidates remain available for review.",
            "Passing geometry filters does not confirm that a colored component is a candlestick.",
            "Body/wick separation uses row pixel density; thin bodies, hollow candles, "
            "and overlays may be misclassified.",
            "Shape metrics are normalized pixel proportions, not calibrated price or "
            "statistical confidence values.",
            "No OHLC prices are inferred; pixel coordinates require chart-axis calibration.",
            "No support, resistance, trendline, or pattern is confirmed by this detector.",
            "Chart region is heuristic and may include indicators, overlays, or drawing objects.",
            "Chart theme, zoom, overlays, and video compression can affect detection.",
        ],
    }
