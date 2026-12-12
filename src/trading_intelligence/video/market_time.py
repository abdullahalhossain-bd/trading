"""Resolve video-frame time to exchange time without inventing recording timestamps."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class MarketTimeError(ValueError):
    """Raised when video time cannot be mapped safely to exchange time."""


def _aware_datetime(value: str, field: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise MarketTimeError(f"{field} must be an ISO-8601 datetime.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise MarketTimeError(f"{field} must include a timezone offset.")
    return parsed


def resolve_frame_market_time(
    *,
    frame_timestamp_ms: int,
    exchange_timezone: str,
    recording_started_at: str | None = None,
    upload_published_at: str | None = None,
    allow_upload_time_proxy: bool = False,
) -> dict[str, Any]:
    """Resolve a frame timestamp using recording time, or an explicitly allowed upload proxy.

    Upload/publish time is never silently treated as recording time. A proxy result
    remains provisional and must not independently authorize exact-price matching.
    """
    if isinstance(frame_timestamp_ms, bool) or not isinstance(frame_timestamp_ms, int):
        raise MarketTimeError("frame_timestamp_ms must be a non-negative integer.")
    if frame_timestamp_ms < 0:
        raise MarketTimeError("frame_timestamp_ms must be a non-negative integer.")
    try:
        exchange_zone = ZoneInfo(exchange_timezone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise MarketTimeError(f"Unknown exchange timezone: {exchange_timezone}") from exc

    if recording_started_at:
        origin = _aware_datetime(recording_started_at, "recording_started_at")
        source = "recording_start"
        status = "recording_time_based"
        exact = True
    elif upload_published_at and allow_upload_time_proxy:
        origin = _aware_datetime(upload_published_at, "upload_published_at")
        source = "upload_published_at_proxy"
        status = "provisional_upload_time_proxy"
        exact = False
    else:
        return {
            "status": "unresolved",
            "reason": "recording_start_missing",
            "exchange_timezone": exchange_timezone,
            "market_time_exact": False,
        }

    frame_time = origin.astimezone(UTC) + timedelta(milliseconds=frame_timestamp_ms)
    return {
        "status": status,
        "source": source,
        "frame_time_utc": frame_time.isoformat(),
        "frame_time_exchange": frame_time.astimezone(exchange_zone).isoformat(),
        "exchange_timezone": exchange_timezone,
        "market_time_exact": exact,
        "warning": (
            None
            if exact
            else "Upload time may differ from recording time; candle matching is provisional."
        ),
    }


def match_historical_candle(
    candles: list[dict[str, Any]],
    *,
    frame_time_utc: str,
    timeframe_seconds: int,
) -> dict[str, Any]:
    """Find the frame's candle and prior closed candle without hiding look-ahead risk."""
    if (
        isinstance(timeframe_seconds, bool)
        or not isinstance(timeframe_seconds, int)
        or timeframe_seconds <= 0
    ):
        raise MarketTimeError("timeframe_seconds must be a positive integer.")
    target = _aware_datetime(frame_time_utc, "frame_time_utc").astimezone(UTC)
    containing: list[tuple[datetime, dict[str, Any]]] = []
    prior_closed: list[tuple[datetime, dict[str, Any]]] = []
    for candle in candles:
        try:
            opened = _aware_datetime(str(candle["open_time"]), "candle.open_time")
            opened = opened.astimezone(UTC)
            values = {key: float(candle[key]) for key in ("open", "high", "low", "close")}
            volume = float(candle.get("volume", 0))
        except (KeyError, TypeError, ValueError, MarketTimeError):
            continue
        if not all(
            value == value and abs(value) != float("inf") for value in (*values.values(), volume)
        ):
            continue
        if volume < 0:
            continue
        if values["high"] < max(values["open"], values["close"], values["low"]):
            continue
        if values["low"] > min(values["open"], values["close"], values["high"]):
            continue
        normalized = {**candle, **values, "volume": volume}
        candle_end = opened + timedelta(seconds=timeframe_seconds)
        if opened <= target < candle_end:
            containing.append((opened, normalized))
        elif candle_end <= target:
            prior_closed.append((opened, normalized))

    if containing:
        latest_open = max(item[0] for item in containing)
        latest_containing = [item for item in containing if item[0] == latest_open]
        if len(containing) != 1:
            return {
                "status": "ambiguous",
                "reason": (
                    "duplicate_containing_candles"
                    if len(latest_containing) > 1
                    else "overlapping_containing_candles"
                ),
                "candidate_open_times_utc": [item[0].isoformat() for item in containing],
                "frame_time_utc": target.isoformat(),
                "timeframe_seconds": timeframe_seconds,
                "market_time_verified": False,
            }
        current = latest_containing[0]
    else:
        current = None

    if prior_closed:
        latest_prior_open = max(item[0] for item in prior_closed)
        latest_prior = [item for item in prior_closed if item[0] == latest_prior_open]
        if len(latest_prior) != 1:
            return {
                "status": "ambiguous",
                "reason": "duplicate_prior_closed_candles",
                "candidate_open_times_utc": [item[0].isoformat() for item in latest_prior],
                "frame_time_utc": target.isoformat(),
                "timeframe_seconds": timeframe_seconds,
                "market_time_verified": False,
            }
        previous = latest_prior[0]
    else:
        previous = None
    if current is None and previous is None:
        return {"status": "not_found", "reason": "no_candle_or_prior_closed_candle_found"}
    current_candle = current[1] if current else None
    previous_candle = previous[1] if previous else None
    return {
        "status": "matched" if current else "matched_previous_closed_only",
        "candle": current_candle or previous_candle,
        "candle_open_time_utc": (current[0].isoformat() if current else previous[0].isoformat()),
        "containing_candle": current_candle,
        "previous_closed_candle": previous_candle,
        "frame_time_utc": target.isoformat(),
        "timeframe_seconds": timeframe_seconds,
        "containing_candle_status": ("forming_at_frame_time" if current else "not_available"),
        "use": "independent_market_context_only",
        "warning": (
            "The candle containing the frame timestamp may include high/low/close "
            "movement that happened after the frame. Use previous_closed_candle for "
            "no-look-ahead comparisons; the containing candle is visual context only."
        ),
    }


def compare_axis_candidates_to_candle(
    candidates: list[dict[str, Any]], candle_match: dict[str, Any]
) -> list[dict[str, Any]]:
    """Add descriptive OHLC-range context without changing candidate prices or scores."""
    if candle_match.get("status") not in {"matched", "matched_previous_closed_only"}:
        return [{**item, "market_context": "unavailable"} for item in candidates]
    candle = candle_match.get("previous_closed_candle")
    if not isinstance(candle, dict):
        return [
            {
                **item,
                "market_context": "unavailable_no_prior_closed_candle",
                "forming_candle_available": bool(candle_match.get("containing_candle")),
            }
            for item in candidates
        ]
    low, high = float(candle["low"]), float(candle["high"])
    ohlc = [float(candle[key]) for key in ("open", "high", "low", "close")]
    result = []
    for item in candidates:
        price = float(item["price"])
        nearest = min(abs(price - value) for value in ohlc)
        result.append(
            {
                **item,
                "market_context": (
                    "within_previous_closed_candle_range"
                    if low <= price <= high
                    else "outside_previous_closed_candle_range"
                ),
                "market_context_reference": "previous_closed_candle",
                "distance_to_nearest_ohlc": round(nearest, 10),
                "market_context_is_not_ground_truth": True,
            }
        )
    return result
