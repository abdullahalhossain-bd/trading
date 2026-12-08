from pathlib import Path
from typing import Any


class ChartStructureUnavailableError(RuntimeError):
    """Raised when OpenCV is not installed."""


class ChartStructureFrameError(RuntimeError):
    """Raised when a chart frame cannot be decoded."""


def analyze_chart_structure(frame_path: Path) -> dict[str, Any]:
    """Return conservative pixel-level candle and line candidates from one frame.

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

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Broad red/green masks support common dark/light chart themes. They are candidates,
    # not proof that a component is a candle; UI icons and overlays can also match.
    red_a = cv2.inRange(hsv, np.array([0, 55, 45]), np.array([12, 255, 255]))
    red_b = cv2.inRange(hsv, np.array([168, 55, 45]), np.array([180, 255, 255]))
    green = cv2.inRange(hsv, np.array([30, 35, 35]), np.array([100, 255, 255]))
    masks = {
        "bullish_color_candidate": green,
        "bearish_color_candidate": cv2.bitwise_or(red_a, red_b),
    }

    components = []
    for color_class, mask in masks.items():
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for index in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[index])
            if area < 5 or h < 3 or w > max(40, int(width * 0.08)):
                continue
            if h > int(height * 0.35):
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
    return {
        "frame": frame_path.name,
        "image_width": width,
        "image_height": height,
        "detector": "opencv_color_components_hough_v1",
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
            "Chart theme, zoom, overlays, and video compression can affect detection.",
        ],
    }
