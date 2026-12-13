"""Convert reviewed candle pixel geometry into scale-invariant OHLC shapes.

Pixel-derived OHLC remains a candidate until independently verified against
broker candles. Unknown candle direction and unresolved bodies are rejected.
"""
from __future__ import annotations

from collections.abc import Iterable
from math import isfinite
from typing import Any


def geometry_to_candle_shapes(
    detected_candles: Iterable[dict[str, Any]],
    *,
    video_timestamp_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Convert candle_geometry.extract_candle_geometry()['candles'] to matcher input.

    Input candidates must be in left-to-right order. Pixel y is inverted so
    higher chart positions map to higher synthetic prices. Synthetic values
    preserve body/wick ratios; they are not actual instrument prices.
    """
    if video_timestamp_ms is not None and (
        isinstance(video_timestamp_ms, bool)
        or not isinstance(video_timestamp_ms, int)
        or video_timestamp_ms < 0
    ):
        raise ValueError("video_timestamp_ms must be a non-negative integer.")

    shapes: list[dict[str, Any]] = []
    previous_x: float | None = None
    for item in detected_candles:
        if not isinstance(item, dict):
            continue

        # Direct OHLC is accepted for callers with independently axis-mapped data.
        if all(key in item and item[key] is not None for key in ("open", "high", "low", "close")):
            try:
                shape = {key: float(item[key]) for key in ("open", "high", "low", "close")}
            except (TypeError, ValueError, OverflowError):
                continue
            if not all(isfinite(value) for value in shape.values()):
                continue
            if not shape["high"] >= max(shape["open"], shape["close"]) >= min(
                shape["open"], shape["close"]
            ) >= shape["low"]:
                continue
            x_value = item.get("x_center", item.get("candle_x_px"))
            if x_value is not None:
                x = float(x_value)
                if not isfinite(x) or (previous_x is not None and x <= previous_x):
                    raise ValueError("detected_candles must be sorted left-to-right by x.")
                previous_x = x
            shapes.append(shape)
            continue

        # Native extract_candle_geometry output fields.
        try:
            high_y = float(item["high_y"])
            low_y = float(item["low_y"])
            body_top_y = float(item["body_top_y"])
            body_bottom_y = float(item["body_bottom_y"])
            x = float(item["x_center"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not all(isfinite(value) for value in (high_y, low_y, body_top_y, body_bottom_y, x)):
            continue
        if not high_y <= body_top_y <= body_bottom_y <= low_y:
            continue
        if previous_x is not None and x <= previous_x:
            raise ValueError("detected_candles must be sorted left-to-right by x.")
        previous_x = x

        direction = item.get("direction_candidate")
        if direction == "bullish_color_candidate":
            open_value, close_value = -body_bottom_y, -body_top_y
        elif direction == "bearish_color_candidate":
            open_value, close_value = -body_top_y, -body_bottom_y
        else:
            # A monochrome/unknown-color body does not reveal open vs close.
            continue

        shapes.append(
            {
                "open": open_value,
                "high": -high_y,
                "low": -low_y,
                "close": close_value,
                "source_x_center": x,
                "geometry_confidence_heuristic": item.get(
                    "geometry_confidence_heuristic"
                ),
                "interpretation_status": "unverified_pixel_shape_candidate",
            }
        )

    if video_timestamp_ms is not None and shapes:
        shapes[-1]["video_timestamp_ms"] = video_timestamp_ms
    return shapes
