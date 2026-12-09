"""Independent chart-axis calibration and pixel-to-OHLC candidate reconstruction."""

from __future__ import annotations

from datetime import UTC, datetime
from math import isfinite
from typing import Any

from trading_intelligence.video.chart_matching import ChartMappingError, price_at_pixel


def calibrate_time_axis(pixel_time_anchors: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit pixel-x to UTC epoch seconds from two or more labelled time anchors."""
    if len(pixel_time_anchors) < 2:
        raise ChartMappingError("At least two visible time-axis anchors are required.")
    points: list[tuple[float, float]] = []
    for anchor in pixel_time_anchors:
        try:
            if isinstance(anchor["pixel_x"], bool):
                raise ValueError("boolean pixel coordinate")
            pixel_x = float(anchor["pixel_x"])
            raw_time = anchor["market_time"]
            parsed = (
                datetime.fromisoformat(raw_time.replace("Z", "+00:00"))
                if isinstance(raw_time, str)
                else raw_time
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ChartMappingError("Each time anchor needs pixel_x and ISO market_time.") from exc
        if not isfinite(pixel_x) or not isinstance(parsed, datetime) or parsed.tzinfo is None:
            raise ChartMappingError("Time anchors must be finite and timezone-aware.")
        points.append((pixel_x, parsed.astimezone(UTC).timestamp()))
    xs = [point[0] for point in points]
    if len(set(xs)) < 2:
        raise ChartMappingError("Time anchors must have distinct pixel positions.")
    mean_x = sum(xs) / len(xs)
    mean_t = sum(point[1] for point in points) / len(points)
    denominator = sum((x - mean_x) ** 2 for x in xs)
    slope = sum((x - mean_x) * (stamp - mean_t) for x, stamp in points) / denominator
    if not isfinite(slope) or slope <= 0:
        raise ChartMappingError("Time-axis anchors must increase from left to right.")
    intercept = mean_t - slope * mean_x
    residuals = [abs(slope * x + intercept - stamp) for x, stamp in points]
    return {
        "seconds_per_pixel": slope,
        "intercept_epoch_seconds": intercept,
        "max_anchor_error_seconds": max(residuals),
        "anchor_count": len(points),
        "timestamp_policy": "linear_axis_fit_then_utc_timeframe_floor",
    }


def market_time_at_pixel(pixel_x: float, calibration: dict[str, Any]) -> datetime:
    try:
        value = (
            calibration["seconds_per_pixel"] * float(pixel_x)
            + calibration["intercept_epoch_seconds"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ChartMappingError("A valid time-axis calibration and pixel x are required.") from exc
    if not isfinite(value):
        raise ChartMappingError("Mapped market time is not finite.")
    try:
        return datetime.fromtimestamp(value, tz=UTC)
    except (OverflowError, OSError, ValueError) as exc:
        raise ChartMappingError("Mapped market time is outside the supported UTC range.") from exc


def reconstruct_ohlc_candidates(
    pixel_candles: list[dict[str, Any]],
    *,
    price_calibration: dict[str, float],
    time_calibration: dict[str, Any],
    timeframe_seconds: int,
    color_direction_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Convert geometry into OHLC candidates only when candle direction is known.

    The color mapping is caller-supplied because chart themes differ. Unknown
    colors retain high/low and body bounds but do not fabricate open/close.
    """
    if (
        isinstance(timeframe_seconds, bool)
        or not isinstance(timeframe_seconds, int)
        or timeframe_seconds <= 0
    ):
        raise ChartMappingError("Timeframe must be a positive integer number of seconds.")
    mapping = color_direction_map or {}
    if any(value not in {"bullish", "bearish"} for value in mapping.values()):
        raise ChartMappingError("Color direction map values must be bullish or bearish.")

    results = []
    for index, candle in enumerate(pixel_candles):
        try:
            high = price_at_pixel(candle["high_y"], price_calibration)
            low = price_at_pixel(candle["low_y"], price_calibration)
            center_time = market_time_at_pixel(candle["x_center"], time_calibration)
        except (KeyError, TypeError, ValueError) as exc:
            raise ChartMappingError(f"Malformed pixel candle at index {index}.") from exc
        if high < low:
            high, low = low, high
        raw_epoch = center_time.timestamp()
        bar_epoch = int(raw_epoch // timeframe_seconds) * timeframe_seconds
        bar_time = datetime.fromtimestamp(bar_epoch, tz=UTC)
        direction = mapping.get(candle.get("direction_candidate"))
        body_top_y = candle.get("body_top_y")
        body_bottom_y = candle.get("body_bottom_y")
        open_price = close_price = None
        status = "incomplete_unknown_candle_direction"
        if direction and body_top_y is not None and body_bottom_y is not None:
            body_high = price_at_pixel(body_top_y, price_calibration)
            body_low = price_at_pixel(body_bottom_y, price_calibration)
            body_high, body_low = max(body_high, body_low), min(body_high, body_low)
            if direction == "bullish":
                open_price, close_price = body_low, body_high
            else:
                open_price, close_price = body_high, body_low
            status = "ohlc_candidate_needs_mt5_verification"
        results.append(
            {
                "candidate_id": candle.get("candidate_id", f"candle-{index}"),
                "timestamp": bar_time.isoformat(),
                "mapped_center_time": center_time.isoformat(),
                "open": open_price,
                "high": high,
                "low": low,
                "close": close_price,
                "direction": direction,
                "geometry_confidence_heuristic": candle.get("geometry_confidence_heuristic"),
                "status": status,
            }
        )
    return {
        "status": "needs_mt5_verification",
        "candidate_count": len(results),
        "timeframe_seconds": timeframe_seconds,
        "price_axis_max_anchor_error": price_calibration.get("max_anchor_error"),
        "time_axis_max_anchor_error_seconds": time_calibration.get("max_anchor_error_seconds"),
        "candles": results,
        "limitations": [
            "Timeframe floor is a candidate bar-open assignment, not a visual guarantee.",
            "Open/close require an explicitly configured chart color convention.",
            "Monochrome and unknown-color candles retain null open/close values.",
            "Every reconstructed candle must be matched to broker OHLC before verification.",
        ],
    }
