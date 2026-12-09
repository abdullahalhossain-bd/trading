from __future__ import annotations

from datetime import UTC, datetime, time, timedelta
from typing import Literal

TIMEFRAME_SECONDS = {
    "M1": 60,
    "M2": 120,
    "M3": 180,
    "M4": 240,
    "M5": 300,
    "M6": 360,
    "M10": 600,
    "M12": 720,
    "M15": 900,
    "M20": 1200,
    "M30": 1800,
    "H1": 3600,
    "H2": 7200,
    "H3": 10800,
    "H4": 14400,
    "H6": 21600,
    "H8": 28800,
    "H12": 43200,
    "D1": 86400,
    "W1": 604800,
}


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def is_expected_bar_open(
    timestamp: datetime,
    *,
    calendar: Literal["continuous", "weekdays", "exness_xauusd"],
) -> bool:
    """Return whether a UTC bar-open timestamp belongs to the configured schedule.

    'weekdays' is a generic weekday calendar.
    'exness_xauusd' is an approximate XAUUSD session calendar.
    Broker holidays and daylight-saving/session changes require updates.
    """
    value = _utc(timestamp)

    if calendar == "continuous":
        return True

    if calendar == "weekdays":
        return value.weekday() < 5

    if calendar == "exness_xauusd":
        weekday = value.weekday()
        clock = value.time().replace(tzinfo=None)

        # Monday-Thursday: 00:00-21:58 and 23:00-24:00 UTC.
        if weekday <= 3:
            return clock < time(21, 58) or clock >= time(23, 0)

        # Friday: 00:00-21:58 UTC.
        if weekday == 4:
            return clock < time(21, 58)

        # Saturday: closed.
        if weekday == 5:
            return False

        # Sunday: session starts at 23:01 UTC.
        return clock >= time(23, 1)

    raise ValueError(f"Unsupported market calendar: {calendar}")


def find_candle_gaps(
    candles: list[dict],
    *,
    timeframe: str,
    calendar: Literal["continuous", "weekdays", "exness_xauusd"],
    max_reported: int = 500,
) -> list[dict]:
    """Find absent expected candle opens without fabricating replacement bars."""
    timeframe = timeframe.upper()

    if timeframe not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    if calendar not in {"continuous", "weekdays", "exness_xauusd"}:
        raise ValueError(f"Unsupported market calendar: {calendar}")

    if max_reported < 1:
        raise ValueError("max_reported must be positive")

    interval = timedelta(seconds=TIMEFRAME_SECONDS[timeframe])
    timestamps = []

    for candle in candles:
        raw = candle["timestamp"]
        parsed = (
            datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if isinstance(raw, str)
            else raw
        )
        timestamps.append(_utc(parsed))

    ordered = sorted(set(timestamps))
    gaps = []

    for previous, current in zip(ordered, ordered[1:], strict=False):
        expected = previous + interval
        missing_count = 0
        missing_timestamps = []

        while expected < current:
            if is_expected_bar_open(expected, calendar=calendar):
                missing_count += 1

                if len(missing_timestamps) < max_reported:
                    missing_timestamps.append(expected.isoformat())

            expected += interval

        if missing_count:
            gaps.append(
                {
                    "from": previous.isoformat(),
                    "to": current.isoformat(),
                    "missing_count": missing_count,
                    "missing_timestamps": missing_timestamps,
                    "truncated": missing_count > max_reported,
                    "calendar": calendar,
                }
            )

    return gaps
