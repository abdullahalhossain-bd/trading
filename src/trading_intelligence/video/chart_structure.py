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
        else {"x": 0, "y": 0, "width": width, "height": height}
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

    # Use a lower row-density threshold so the two vertical borders of a hollow
    # candle body remain part of the body band instead of being mistaken for wicks.
    # Only a contiguous multi-row band can become a body candidate.
    candle_geometry = []
    for component in components:
        box = component["bbox"]
        x0, y0 = box["x"], box["y"]
        x1, y1 = x0 + box["width"], y0 + box["height"]
        local = masks[component["color_class"]][y0:y1, x0:x1]
        row_counts = np.count_nonzero(local, axis=1)
        max_row = int(row_counts.max()) if row_counts.size else 0
        body_threshold = max(2, int(np.ceil(max_row * 0.15)))
        row_spans = np.zeros(row_counts.shape, dtype=np.int32)
        for row_index, row in enumerate(local):
            active_columns = np.flatnonzero(row)
            if active_columns.size:
                row_spans[row_index] = int(active_columns[-1] - active_columns[0] + 1)
        minimum_body_span = max(2, int(np.ceil(local.shape[1] * 0.60)))
        body_row_mask = (row_counts >= body_threshold) & (
            row_spans >= minimum_body_span
        )

        # Find contiguous body bands. This prevents isolated horizontal marks
        # elsewhere in a connected component from stretching the body bbox.
        bands = []
        band_start = None
        for row_index, is_body_row in enumerate(body_row_mask):
            if is_body_row and band_start is None:
                band_start = row_index
            elif not is_body_row and band_start is not None:
                if row_index - band_start >= 2:
                    bands.append((band_start, row_index - 1))
                band_start = None
        if band_start is not None and len(body_row_mask) - band_start >= 2:
            bands.append((band_start, len(body_row_mask) - 1))
        if not bands:
            continue

        body_top_local, body_bottom_local = max(
            bands,
            key=lambda band: (
                band[1] - band[0] + 1,
                int(row_counts[band[0] : band[1] + 1].sum()),
            ),
        )
        body_pixels = np.argwhere(local[body_top_local : body_bottom_local + 1] > 0)
        if body_pixels.size == 0:
            continue
        body_x0 = int(body_pixels[:, 1].min()) + x0
        body_x1 = int(body_pixels[:, 1].max()) + x0 + 1
        body_y0 = body_top_local + y0
        body_y1 = body_bottom_local + y0 + 1
        if body_x1 - body_x0 < 2:
            continue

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
        body_row_coverage = float(
            np.count_nonzero(row_counts[body_top_local : body_bottom_local + 1] >= 2)
            / body_height
        )
        if body_fill_ratio >= 0.65:
            body_style = "solid_body_candidate"
        elif body_fill_ratio >= 0.15 and body_row_coverage >= 0.75:
            body_style = "hollow_or_outline_body_candidate"
        else:
            body_style = "sparse_body_candidate"

        geometry_quality = (
            "medium_heuristic"
            if body_width <= 18
            and body_height >= 3
            and body_fill_ratio >= 0.15
            and body_row_coverage >= 0.75
            else "low_heuristic"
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
                    "row_coverage": round(body_row_coverage, 3),
                    "style_candidate": body_style,
                },
                "upper_wick": {
                    "x": round((body_x0 + body_x1 - 1) / 2, 2),
                    "y": body_y0 - upper_length - (1 if upper_length else 0),
                    "length_px": upper_length,
                },
                "lower_wick": {
                    "x": round((body_x0 + body_x1 - 1) / 2, 2),
                    "y": body_y1,
                    "length_px": lower_length,
                },
                "full_candle_bbox": box,
                "geometry_quality": geometry_quality,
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
        "detector": "opencv_connected_wick_geometry_v4",
        "chart_region_candidate": chart_region,
        "candle_search_scope": (
            "chart_region_candidate" if chart_region else "full_frame_fallback"
        ),
        "candle_component_candidates": components[:1000],
        "candle_geometry_candidates": candle_geometry[:1000],
        "line_candidates": lines[:100],
        "counts": {
            "color_components": len(components),
            "candle_geometry_candidates": len(candle_geometry),
            "upper_wicks_detected": sum(c["upper_wick"]["length_px"] > 0 for c in candle_geometry),
            "lower_wicks_detected": sum(c["lower_wick"]["length_px"] > 0 for c in candle_geometry),
            "hollow_body_candidates": sum(
                c["body"]["style_candidate"] == "hollow_or_outline_body_candidate"
                for c in candle_geometry
            ),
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
            "Colored components and separated body/wick geometry are heuristic candidates, "
            "not confirmed candlesticks.",
            "Contiguous row-density bands improve hollow-body handling, but overlapping "
            "candles, low-contrast outlines, and overlays may still be misclassified.",
            "No OHLC prices are inferred; pixel coordinates require chart-axis calibration.",
            "No support, resistance, trendline, or pattern is confirmed by this detector.",
            "Chart region is heuristic and may include indicators, overlays, or drawing objects.",
            "Chart theme, zoom, overlays, and video compression can affect detection.",
        ],
    }
