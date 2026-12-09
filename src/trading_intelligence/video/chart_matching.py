"""Conservative mapping and verification of video-derived candles against MT5 history.

All market timestamps must be explicitly anchored to timezone-aware UTC values.
The module never infers a market date or timezone from video playback time.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from math import isfinite
from typing import Any


class ChartMappingError(ValueError):
    """Raised when chart-to-market mapping inputs are incomplete or invalid."""


def calibrate_price_axis(
    pixel_price_anchors: list[dict[str, float]],
) -> dict[str, float]:
    """Fit a linear pixel-y to price mapping from at least two independent labels."""
    if len(pixel_price_anchors) < 2:
        raise ChartMappingError("At least two visible price-axis anchors are required.")
    points = [(float(p["pixel_y"]), float(p["price"])) for p in pixel_price_anchors]
    if not all(isfinite(x) and isfinite(y) for x, y in points):
        raise ChartMappingError("Price-axis anchors must contain finite numbers.")
    xs = [p[0] for p in points]
    if len(set(xs)) < 2:
        raise ChartMappingError("Price-axis anchors must have distinct pixel positions.")
    mean_x = sum(xs) / len(xs)
    mean_y = sum(p[1] for p in points) / len(points)
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator <= 0:
        raise ChartMappingError("Price-axis calibration is singular.")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / denominator
    intercept = mean_y - slope * mean_x
    residuals = [abs((slope * x + intercept) - y) for x, y in points]
    return {
        "price_per_pixel": slope,
        "intercept": intercept,
        "max_anchor_error": max(residuals),
        "anchor_count": len(points),
    }


def price_at_pixel(pixel_y: float, calibration: dict[str, float]) -> float:
    value = calibration["price_per_pixel"] * float(pixel_y) + calibration["intercept"]
    if not isfinite(value):
        raise ChartMappingError("Calibrated price is not finite.")
    return value


def map_video_time_to_market(
    video_timestamp_ms: int,
    *,
    anchor_video_timestamp_ms: int,
    anchor_market_time: datetime,
) -> datetime:
    """Map playback time from one explicit UTC market-time anchor (1x playback)."""
    if anchor_market_time.tzinfo is None:
        raise ChartMappingError("Market-time anchor must be timezone-aware.")
    market_utc = anchor_market_time.astimezone(UTC)
    delta_ms = int(video_timestamp_ms) - int(anchor_video_timestamp_ms)
    return market_utc + timedelta(milliseconds=delta_ms)


def match_chart_candles(
    chart_candles: list[dict[str, Any]],
    mt5_candles: list[dict[str, Any]],
    *,
    timeframe_seconds: int,
    price_tolerance: float,
) -> dict[str, Any]:
    """Match reconstructed OHLC candidates to MT5 bars by time and bounded price error."""
    if timeframe_seconds <= 0 or price_tolerance < 0:
        raise ChartMappingError("Timeframe and price tolerance must be non-negative.")
    indexed: dict[datetime, dict[str, Any]] = {}
    for candle in mt5_candles:
        timestamp = _parse_utc(candle["timestamp"])
        indexed[timestamp] = candle

    results = []
    matched = 0
    for candidate in chart_candles:
        timestamp = _parse_utc(candidate["timestamp"])
        source = indexed.get(timestamp)
        if source is None:
            results.append(
                {
                    "timestamp": timestamp.isoformat(),
                    "status": "unmatched_no_exact_mt5_bar",
                    "mt5_timestamp": None,
                    "max_ohlc_error": None,
                }
            )
            continue
        errors = {
            key: abs(float(candidate[key]) - float(source[key]))
            for key in ("open", "high", "low", "close")
        }
        if not all(isfinite(v) for v in errors.values()):
            raise ChartMappingError("OHLC values must be finite.")
        maximum = max(errors.values())
        ok = maximum <= price_tolerance
        matched += int(ok)
        results.append(
            {
                "timestamp": timestamp.isoformat(),
                "status": "verified_match" if ok else "ohlc_mismatch",
                "mt5_timestamp": timestamp.isoformat(),
                "ohlc_absolute_errors": errors,
                "max_ohlc_error": maximum,
                "price_tolerance": price_tolerance,
            }
        )
    return {
        "status": "verified" if results and matched == len(results) else "needs_review",
        "matched_count": matched,
        "candidate_count": len(results),
        "match_ratio": matched / len(results) if results else 0.0,
        "timeframe_seconds": timeframe_seconds,
        "price_tolerance": price_tolerance,
        "results": results,
        "limitations": [
            "Exact UTC timestamps are required; no nearest-bar guessing is performed.",
            "Chart OHLC candidates must be independently reconstructed from pixels.",
            "This result does not establish strategy profitability or trade correctness.",
        ],
    }


def _parse_utc(value: datetime | str) -> datetime:
    parsed = (
        datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    )
    if parsed.tzinfo is None:
        raise ChartMappingError("Candle timestamps must be timezone-aware.")
    return parsed.astimezone(UTC)
