"""Track ICT/SMC time-based liquidity levels in America/New_York."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, time, timedelta
from math import isfinite
from typing import Any, Literal
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")
SweepType = Literal["WICK_SWEEP", "BODY_BREAK", "UNSWEPT"]
PoolType = Literal["PDH", "PDL", "PWH", "PWL", "ASIAN_HIGH", "ASIAN_LOW"]


@dataclass(frozen=True, slots=True)
class TimeLiquidityPool:
    """A time-derived reference level and its first subsequent sweep."""

    pool_type: PoolType
    period_label: str
    price: float
    formed_end_index: int
    swept: bool = False
    sweep_index: int | None = None
    sweep_type: SweepType = "UNSWEPT"


def _parse_ny_dt(timestamp: str | datetime) -> datetime:
    """Parse an ISO timestamp; naive values are explicitly treated as UTC."""
    try:
        if isinstance(timestamp, datetime):
            parsed = timestamp
        elif isinstance(timestamp, str) and timestamp.strip():
            parsed = datetime.fromisoformat(timestamp.strip().replace("Z", "+00:00"))
        else:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("timestamp must be a valid ISO-8601 string or datetime") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(NY_TZ)


def classify_killzone(timestamp: str | datetime) -> str:
    """Classify a timestamp using New York wall-clock time (EST/EDT aware)."""
    local_time = _parse_ny_dt(timestamp).time().replace(tzinfo=None)
    if local_time >= time(20, 0):
        return "ASIAN_RANGE"
    if time(2, 0) <= local_time < time(5, 0):
        return "LONDON_KZ"
    if time(7, 0) <= local_time < time(10, 0):
        return "NY_AM_KZ"
    if time(10, 0) <= local_time < time(12, 0):
        return "LONDON_CLOSE_KZ"
    return "OFF_SESSION"


def _track_sweep(
    candles: list[dict[str, Any]],
    start_index: int,
    level: float,
    *,
    is_high: bool,
) -> tuple[bool, int | None, SweepType]:
    """Return the first later candle that trades beyond a level."""
    for index in range(start_index, len(candles)):
        high = candles[index]["high"]
        low = candles[index]["low"]
        close = candles[index]["close"]
        if is_high and high > level:
            return True, index, "WICK_SWEEP" if close <= level else "BODY_BREAK"
        if not is_high and low < level:
            return True, index, "WICK_SWEEP" if close >= level else "BODY_BREAK"
    return False, None, "UNSWEPT"


def detect_time_based_liquidity(candles: list[dict[str, Any]]) -> dict[str, Any]:
    """Build Asian, previous-day and previous-ISO-week pools.

    Candle timestamps must be strictly increasing. Each candle needs timestamp,
    high, low and close. Pool sweep checks begin only after the pool has formed.
    """
    if not isinstance(candles, list):
        raise ValueError("candles must be a list")
    if not candles:
        return {"killzone_tags": [], "pools": []}
    if len(candles) > 100_000:
        raise ValueError("At most 100000 candles can be analyzed per request")

    normalized: list[dict[str, Any]] = []
    local_datetimes: list[datetime] = []
    previous_utc: datetime | None = None
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise ValueError(f"candles[{index}] must be an object")
        local_dt = _parse_ny_dt(candle.get("timestamp"))
        utc_dt = local_dt.astimezone(UTC)
        if previous_utc is not None and utc_dt <= previous_utc:
            raise ValueError("Candle timestamps must be strictly increasing and unique")
        previous_utc = utc_dt
        values: dict[str, Any] = {"timestamp": candle["timestamp"]}
        for field in ("high", "low", "close"):
            try:
                raw = candle[field]
                if isinstance(raw, bool):
                    raise TypeError
                number = float(raw)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"candles[{index}].{field} must be numeric") from exc
            if not isfinite(number):
                raise ValueError(f"candles[{index}].{field} must be finite")
            values[field] = number
        if values["high"] < max(values["low"], values["close"]):
            raise ValueError(f"candles[{index}] has inconsistent OHLC values")
        if values["low"] > min(values["high"], values["close"]):
            raise ValueError(f"candles[{index}] has inconsistent OHLC values")
        normalized.append(values)
        local_datetimes.append(local_dt)

    killzone_tags: list[str] = []
    daily_bars: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    weekly_bars: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    asian_bars: dict[str, list[tuple[int, dict[str, Any]]]] = {}

    for index, (candle, local_dt) in enumerate(zip(normalized, local_datetimes, strict=True)):
        killzone = classify_killzone(local_dt)
        killzone_tags.append(killzone)
        day_key = local_dt.date().isoformat()
        iso_year, iso_week, _ = local_dt.isocalendar()
        week_key = f"{iso_year}-W{iso_week:02d}"
        daily_bars.setdefault(day_key, []).append((index, candle))
        weekly_bars.setdefault(week_key, []).append((index, candle))

        if killzone == "ASIAN_RANGE":
            # Evening bars belong to the next New York calendar/trading day.
            asian_day = (
                (local_dt.date() + timedelta(days=1)).isoformat()
                if local_dt.hour >= 20
                else day_key
            )
            asian_bars.setdefault(asian_day, []).append((index, candle))

    pools: list[TimeLiquidityPool] = []

    def append_pair(
        pool_high_type: PoolType,
        pool_low_type: PoolType,
        period_label: str,
        items: list[tuple[int, dict[str, Any]]],
    ) -> None:
        end_index = items[-1][0]
        for pool_type, price, is_high in (
            (pool_high_type, max(item["high"] for _, item in items), True),
            (pool_low_type, min(item["low"] for _, item in items), False),
        ):
            swept, sweep_index, sweep_type = _track_sweep(
                normalized, end_index + 1, price, is_high=is_high
            )
            pools.append(
                TimeLiquidityPool(
                    pool_type=pool_type,
                    period_label=period_label,
                    price=price,
                    formed_end_index=end_index,
                    swept=swept,
                    sweep_index=sweep_index,
                    sweep_type=sweep_type,
                )
            )

    for period_label, items in asian_bars.items():
        append_pair("ASIAN_HIGH", "ASIAN_LOW", period_label, items)

    sorted_days = sorted(daily_bars)
    for index in range(len(sorted_days) - 1):
        previous_day = sorted_days[index]
        append_pair("PDH", "PDL", previous_day, daily_bars[previous_day])

    sorted_weeks = sorted(weekly_bars)
    for index in range(len(sorted_weeks) - 1):
        previous_week = sorted_weeks[index]
        append_pair("PWH", "PWL", previous_week, weekly_bars[previous_week])

    return {
        "killzone_tags": killzone_tags,
        "pools": [asdict(pool) for pool in pools],
    }
