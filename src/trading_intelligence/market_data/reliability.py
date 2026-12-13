"""Pure validation and reconciliation helpers for broker market data.

All timestamps are normalized to UTC. Session calendars are injected by callers:
the module deliberately does not assume that every broker/symbol trades 24/7.
"""

from __future__ import annotations

from collections.abc import (
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from datetime import UTC, datetime, timedelta
from math import isfinite
from statistics import median

TIMEFRAME_SECONDS: dict[str, int] = {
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


def _utc(value: datetime | str) -> datetime:
    parsed = (
        datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    )
    if parsed.tzinfo is None:
        raise ValueError("Candle timestamps must be timezone-aware.")
    return parsed.astimezone(UTC)


def _timestamp(candle: Mapping[str, object]) -> datetime:
    return _utc(candle["timestamp"])  # type: ignore[arg-type]


def validate_candles(
    candles: Sequence[Mapping[str, object]],
    *,
    timeframe: str,
    requested_count: int | None = None,
    expected_open: Callable[[datetime, datetime], bool] | None = None,
) -> dict[str, object]:
    """Validate OHLC, duplicates, ordering, coverage and expected interval gaps.

    expected_open(previous, current) should return True only when a candle is
    expected at the next interval. Inject broker/symbol session knowledge here.
    """
    key = timeframe.upper()
    if key not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    interval = TIMEFRAME_SECONDS[key]
    parsed: list[tuple[datetime, Mapping[str, object]]] = []
    invalid_ohlc: list[str] = []
    invalid_timestamps: list[str] = []
    for index, candle in enumerate(candles):
        try:
            stamp = _timestamp(candle)
        except (KeyError, TypeError, ValueError):
            invalid_timestamps.append(str(index))
            continue
        parsed.append((stamp, candle))
        try:
            prices = [float(candle[name]) for name in ("open", "high", "low", "close")]
            if not all(isfinite(price) for price in prices):
                raise ValueError
            open_, high, low, close = prices
            if high < max(open_, low, close) or low > min(open_, high, close):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            invalid_ohlc.append(stamp.isoformat())

    stamps = [stamp for stamp, _ in parsed]
    counts: dict[datetime, int] = {}
    for stamp in stamps:
        counts[stamp] = counts.get(stamp, 0) + 1
    duplicates = sorted(stamp.isoformat() for stamp, count in counts.items() if count > 1)
    ordered = stamps == sorted(stamps)
    unique_sorted = sorted(set(stamps))
    gaps: list[dict[str, object]] = []
    for previous, current in zip(unique_sorted, unique_sorted[1:], strict=False):
        delta = (current - previous).total_seconds()
        if delta > interval and delta % interval == 0:
            missing = []
            cursor = previous
            while (current - cursor).total_seconds() > interval:
                candidate = cursor + timedelta(seconds=interval)
                if candidate >= current:
                    break
                if expected_open is None or expected_open(cursor, candidate):
                    missing.append(candidate.isoformat())
                cursor = candidate
            if missing:
                gaps.append(
                    {
                        "from": previous.isoformat(),
                        "to": current.isoformat(),
                        "missing_timestamps": missing,
                        "missing_count": len(missing),
                    }
                )
    received = len(candles)
    valid = (
        received
        - len(invalid_ohlc)
        - len(invalid_timestamps)
        - sum(count - 1 for count in counts.values() if count > 1)
    )
    return {
        "timeframe": key,
        "requested_count": requested_count,
        "received_count": received,
        "valid_unique_count": max(0, valid),
        "coverage_ratio": (
            round(min(1.0, len(unique_sorted) / requested_count), 6)
            if requested_count and requested_count > 0
            else None
        ),
        "first_timestamp": unique_sorted[0].isoformat() if unique_sorted else None,
        "last_timestamp": unique_sorted[-1].isoformat() if unique_sorted else None,
        "chronological": ordered,
        "duplicate_timestamps": duplicates,
        "invalid_timestamps": invalid_timestamps,
        "invalid_ohlc_timestamps": invalid_ohlc,
        "gaps": gaps,
        "missing_candle_count": sum(int(gap["missing_count"]) for gap in gaps),
        "status": (
            "valid"
            if received
            and not invalid_ohlc
            and not invalid_timestamps
            and not duplicates
            and ordered
            and not gaps
            and (requested_count is None or received >= requested_count)
            else "needs_attention"
        ),
    }


def recoverable_ranges(
    gaps: Iterable[Mapping[str, object]],
    *,
    timeframe: str,
) -> list[tuple[datetime, datetime]]:
    """Convert detected missing timestamps to contiguous half-open fetch ranges."""
    key = timeframe.upper()
    if key not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    from datetime import timedelta

    interval = timedelta(seconds=TIMEFRAME_SECONDS[key])
    missing = sorted(
        {
            _utc(value)
            for gap in gaps
            for value in gap.get("missing_timestamps", [])  # type: ignore[union-attr]
        }
    )
    if not missing:
        return []
    ranges: list[tuple[datetime, datetime]] = []
    start = previous = missing[0]
    for stamp in missing[1:]:
        if stamp - previous != interval:
            ranges.append((start, previous + interval))
            start = stamp
        previous = stamp
    ranges.append((start, previous + interval))
    return ranges


def freshness_state(
    latest_timestamp: datetime | str | None,
    *,
    now: datetime,
    market_open: bool,
    max_delay_seconds: int,
) -> dict[str, object]:
    """Classify freshness without treating a closed market as stale."""
    if max_delay_seconds < 0:
        raise ValueError("max_delay_seconds cannot be negative.")
    if not market_open:
        return {"status": "market_closed", "delay_seconds": None}
    if latest_timestamp is None:
        return {"status": "no_data", "delay_seconds": None}
    delay = max(0.0, (_utc(now) - _utc(latest_timestamp)).total_seconds())
    return {
        "status": "fresh" if delay <= max_delay_seconds else "stale",
        "delay_seconds": round(delay, 3),
    }


def compare_candles(
    left: Sequence[Mapping[str, object]],
    right: Sequence[Mapping[str, object]],
    *,
    tolerance: float,
) -> dict[str, object]:
    """Compare two feeds by exact UTC candle open time and OHLC price tolerance."""
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative.")

    def index(
        items: Sequence[Mapping[str, object]],
    ) -> tuple[dict[datetime, Mapping[str, object]], int, int]:
        indexed: dict[datetime, Mapping[str, object]] = {}
        duplicates = 0
        invalid = 0
        for item in items:
            try:
                stamp = _timestamp(item)
                prices = [float(item[field]) for field in ("open", "high", "low", "close")]
                if not all(isfinite(price) for price in prices):
                    raise ValueError("OHLC values must be finite.")
                open_, high, low, close = prices
                if high < max(open_, low, close) or low > min(open_, high, close):
                    raise ValueError("OHLC values violate candle price bounds.")
            except (KeyError, TypeError, ValueError):
                invalid += 1
                continue
            if stamp in indexed:
                duplicates += 1
                continue
            indexed[stamp] = item
        return indexed, duplicates, invalid

    a, left_duplicates, left_invalid = index(left)
    b, right_duplicates, right_invalid = index(right)
    shared = sorted(a.keys() & b.keys())
    fields = ("open", "high", "low", "close")
    comparisons = []
    breaches = 0
    for stamp in shared:
        differences = {
            field: abs(float(a[stamp][field]) - float(b[stamp][field])) for field in fields
        }
        exceeded = any(value > tolerance for value in differences.values())
        breaches += int(exceeded)
        comparisons.append(
            {
                "timestamp": stamp.isoformat(),
                "absolute_differences": differences,
                "within_tolerance": not exceeded,
            }
        )
    return {
        "matched_count": len(shared),
        "left_only_count": len(a.keys() - b.keys()),
        "right_only_count": len(b.keys() - a.keys()),
        "left_duplicate_count": left_duplicates,
        "right_duplicate_count": right_duplicates,
        "left_invalid_count": left_invalid,
        "right_invalid_count": right_invalid,
        "tolerance": tolerance,
        "breach_count": breaches,
        "comparisons": comparisons,
        "status": (
            "matched"
            if shared
            and not breaches
            and not left_duplicates
            and not right_duplicates
            and not left_invalid
            and not right_invalid
            and not (a.keys() - b.keys())
            and not (b.keys() - a.keys())
            else "needs_attention"
        ),
    }


def map_video_time(
    video_ms: int,
    anchors: Sequence[tuple[int, datetime | str]],
) -> dict[str, object]:
    """Theil-Sen affine mapping; requires >=3 anchors and forbids extrapolation."""
    if len(anchors) < 3:
        raise ValueError("At least three verified video/UTC anchors are required.")
    points = sorted((int(x), int(_utc(y).timestamp() * 1000)) for x, y in anchors)
    if len({x for x, _ in points}) != len(points):
        raise ValueError("Video anchor timestamps must be unique.")
    if not points[0][0] <= video_ms <= points[-1][0]:
        raise ValueError("Video timestamp is outside the verified anchor range.")
    slopes = [
        (y2 - y1) / (x2 - x1) for i, (x1, y1) in enumerate(points) for x2, y2 in points[i + 1 :]
    ]
    slope = median(slopes)
    intercept = median([y - slope * x for x, y in points])
    residuals = [abs(y - (slope * x + intercept)) for x, y in points]
    mapped = datetime.fromtimestamp((slope * video_ms + intercept) / 1000, tz=UTC)
    return {
        "utc_timestamp": mapped.isoformat(),
        "slope": slope,
        "median_anchor_residual_ms": median(residuals),
        "max_anchor_residual_ms": max(residuals),
        "anchor_count": len(points),
        "status": "calibrated",
    }
