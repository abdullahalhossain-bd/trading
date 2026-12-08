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
        left_edges = [
            min(s["start"]["x"], s["end"]["x"])
            for row in rows
            for s in row["segments"]
        ]
        right_edges = [
            max(s["start"]["x"], s["end"]["x"])
            for row in rows
            for s in row["segments"]
        ]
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

    roi = chart_region["bbox"] if chart_region else {
        "x": 0,
        "y": 0,
        "width": width,
        "height": height,
    }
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

    return {
        "frame": frame_path.name,
        "image_width": width,
        "image_height": height,
        "detector": "opencv_color_components_hough_v2",
        "chart_region_candidate": chart_region,
        "candle_search_scope": (
            "chart_region_candidate" if chart_region else "full_frame_fallback"
        ),
        "candle_component_candidates": components[:1000],
        "line_candidates": lines[:100],
        "counts": {
            "color_components": len(components),
            "bullish_color_components": sum(
                c["color_class"] == "bullish_color_candidate" for c in components
            ),
            "bearish_color_components": sum(
                c["color_class"] == "bearish_color_candidate" for c in components
            ),
            "horizontal_lines": sum(
                line["kind"] == "horizontal_line_candidate" for line in lines
            ),
            "diagonal_lines": sum(
                line["kind"] == "diagonal_line_candidate" for line in lines
            ),
        },
        "interpretation_status": "unverified_pixel_geometry",
        "limitations": [
            "Colored components are not confirmed candlesticks; chart UI and drawings may match.",
            "No OHLC prices are inferred; pixel coordinates require chart-axis calibration.",
            "No support, resistance, trendline, or pattern is confirmed by this detector.",
            "Chart region is heuristic and may include indicators, overlays, or drawing objects.",
            "Chart theme, zoom, overlays, and video compression can affect detection.",
        ],
    }
