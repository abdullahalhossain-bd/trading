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


_OHLC_FIELDS = ("open", "high", "low", "close")


def calibrate_price_axis(
    pixel_price_anchors: list[dict[str, float]],
) -> dict[str, float]:
    """Fit a linear pixel-y to price mapping from at least two independent labels."""
    if len(pixel_price_anchors) < 2:
        raise ChartMappingError("At least two visible price-axis anchors are required.")
    try:
        if any(
            isinstance(p[key], bool)
            for p in pixel_price_anchors
            for key in ("pixel_y", "price")
        ):
            raise ValueError("boolean price-axis anchor")
        points = [(float(p["pixel_y"]), float(p["price"])) for p in pixel_price_anchors]
    except (KeyError, TypeError, ValueError) as exc:
        raise ChartMappingError("Each axis anchor needs numeric pixel_y and price values.") from exc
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
    try:
        value = calibration["price_per_pixel"] * float(pixel_y) + calibration["intercept"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ChartMappingError(
            "A valid price-axis calibration and pixel coordinate are required."
        ) from exc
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
    if (
        isinstance(video_timestamp_ms, bool)
        or not isinstance(video_timestamp_ms, int)
        or video_timestamp_ms < 0
        or isinstance(anchor_video_timestamp_ms, bool)
        or not isinstance(anchor_video_timestamp_ms, int)
        or anchor_video_timestamp_ms < 0
    ):
        raise ChartMappingError("Video timestamps must be non-negative integer milliseconds.")
    if not isinstance(anchor_market_time, datetime) or anchor_market_time.tzinfo is None:
        raise ChartMappingError("Market-time anchor must be timezone-aware.")
    return anchor_market_time.astimezone(UTC) + timedelta(
        milliseconds=video_timestamp_ms - anchor_video_timestamp_ms
    )


def _validated_ohlc(candle: dict[str, Any], *, label: str) -> dict[str, float]:
    try:
        if any(isinstance(candle[key], bool) for key in _OHLC_FIELDS):
            raise ValueError("boolean OHLC value")
        values = {key: float(candle[key]) for key in _OHLC_FIELDS}
    except (KeyError, TypeError, ValueError) as exc:
        raise ChartMappingError(f"{label} must contain numeric open, high, low and close.") from exc
    if not all(isfinite(value) for value in values.values()):
        raise ChartMappingError(f"{label} OHLC values must be finite.")
    if values["high"] < max(values["open"], values["close"], values["low"]):
        raise ChartMappingError(f"{label} high is below another OHLC value.")
    if values["low"] > min(values["open"], values["close"], values["high"]):
        raise ChartMappingError(f"{label} low is above another OHLC value.")
    return values


def _index_unique_candles(
    candles: list[dict[str, Any]], *, label: str
) -> dict[datetime, tuple[dict[str, Any], dict[str, float]]]:
    indexed = {}
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise ChartMappingError(f"{label} candle at index {index} must be an object.")
        timestamp = _parse_utc(candle.get("timestamp"))
        if timestamp in indexed:
            raise ChartMappingError(
                f"{label} contains duplicate candle timestamp {timestamp.isoformat()}."
            )
        indexed[timestamp] = (
            candle,
            _validated_ohlc(candle, label=f"{label} candle at {timestamp.isoformat()}"),
        )
    return indexed


def match_chart_candles(
    chart_candles: list[dict[str, Any]],
    mt5_candles: list[dict[str, Any]],
    *,
    timeframe_seconds: int,
    price_tolerance: float,
) -> dict[str, Any]:
    """Match reconstructed OHLC candidates to MT5 bars by time and bounded price error.

    Duplicate timestamps and malformed OHLC are rejected instead of silently allowing
    an arbitrary source bar to win. Only exact UTC bar-open timestamps can match.
    """
    if (
        isinstance(timeframe_seconds, bool)
        or not isinstance(timeframe_seconds, int)
        or timeframe_seconds <= 0
    ):
        raise ChartMappingError("Timeframe must be a positive integer number of seconds.")
    if isinstance(price_tolerance, bool) or not isinstance(price_tolerance, (int, float)):
        raise ChartMappingError("Price tolerance must be a finite non-negative number.")
    if not isfinite(price_tolerance) or price_tolerance < 0:
        raise ChartMappingError("Price tolerance must be a finite non-negative number.")

    chart_index = _index_unique_candles(chart_candles, label="Chart candidates")
    mt5_index = _index_unique_candles(mt5_candles, label="MT5 history")

    results = []
    matched = 0
    for timestamp, (candidate, candidate_ohlc) in chart_index.items():
        source_entry = mt5_index.get(timestamp)
        if source_entry is None:
            results.append(
                {
                    "candidate_id": candidate.get("candidate_id"),
                    "timestamp": timestamp.isoformat(),
                    "status": "unmatched_no_exact_mt5_bar",
                    "mt5_timestamp": None,
                    "ohlc_absolute_errors": None,
                    "max_ohlc_error": None,
                }
            )
            continue

        source, source_ohlc = source_entry
        errors = {key: abs(candidate_ohlc[key] - source_ohlc[key]) for key in _OHLC_FIELDS}
        maximum = max(errors.values())
        ok = maximum <= price_tolerance
        matched += int(ok)
        results.append(
            {
                "candidate_id": candidate.get("candidate_id"),
                "timestamp": timestamp.isoformat(),
                "status": "verified_match" if ok else "ohlc_mismatch",
                "mt5_timestamp": timestamp.isoformat(),
                "symbol": source.get("symbol"),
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
        "timestamp_policy": "exact_utc_bar_open_only",
        "results": results,
        "limitations": [
            "Exact UTC timestamps are required; no nearest-bar guessing is performed.",
            "Chart OHLC candidates must be independently reconstructed from pixels.",
            "This result does not establish strategy profitability or trade correctness.",
        ],
    }


def _parse_utc(value: datetime | str | None) -> datetime:
    try:
        parsed = (
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            if isinstance(value, str)
            else value
        )
    except ValueError as exc:
        raise ChartMappingError("Candle timestamp must be a valid ISO-8601 value.") from exc
    if not isinstance(parsed, datetime) or parsed.tzinfo is None:
        raise ChartMappingError("Candle timestamps must be timezone-aware.")
    try:
        return parsed.astimezone(UTC)
    except (OverflowError, ValueError) as exc:
        raise ChartMappingError("Candle timestamp cannot be represented as UTC.") from exc
