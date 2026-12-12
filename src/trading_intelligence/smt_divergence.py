"""Detect SMT divergence between timestamp-aligned correlated market streams."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from typing import Any, Literal

Correlation = Literal["POSITIVE", "INVERSE"]
Direction = Literal["BULLISH_SMT", "BEARISH_SMT"]


@dataclass(frozen=True, slots=True)
class SMTDivergenceEvent:
    """A confirmed divergence between corresponding swing points."""

    index: int
    timestamp: str
    direction: Direction
    primary_symbol: str
    reference_symbol: str
    correlation: Correlation
    primary_prev_price: float
    primary_curr_price: float
    reference_prev_price: float
    reference_curr_price: float


def _timestamp(value: Any, label: str) -> tuple[datetime, str]:
    if isinstance(value, datetime):
        parsed = value
        original = value.isoformat()
    elif isinstance(value, str) and value.strip():
        original = value
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{label} must be a valid ISO-8601 timestamp") from exc
    else:
        raise ValueError(f"{label} must be a valid ISO-8601 timestamp")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC), original


def _validate_stream(
    candles: list[dict[str, Any]], label: str
) -> list[tuple[datetime, str, float, float]]:
    if not isinstance(candles, list):
        raise ValueError(f"{label} candles must be a list")
    result: list[tuple[datetime, str, float, float]] = []
    previous: datetime | None = None
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise ValueError(f"{label}[{index}] must be an object")
        instant, original = _timestamp(candle.get("timestamp"), f"{label}[{index}].timestamp")
        if previous is not None and instant <= previous:
            raise ValueError(f"{label} timestamps must be strictly increasing and unique")
        previous = instant
        try:
            high_raw, low_raw = candle["high"], candle["low"]
            if isinstance(high_raw, bool) or isinstance(low_raw, bool):
                raise TypeError
            high, low = float(high_raw), float(low_raw)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label}[{index}] high and low must be numeric") from exc
        if not isfinite(high) or not isfinite(low) or high < low:
            raise ValueError(f"{label}[{index}] has invalid high/low values")
        result.append((instant, original, high, low))
    return result


def _find_swings(
    candles: list[tuple[datetime, str, float, float]], left: int, right: int
) -> tuple[list[int], list[int]]:
    highs: list[int] = []
    lows: list[int] = []
    for index in range(left, len(candles) - right):
        window = candles[index - left : index + right + 1]
        high = candles[index][2]
        low = candles[index][3]
        # Strict extrema avoid emitting multiple equal-price pivots in one plateau.
        if high == max(item[2] for item in window) and sum(item[2] == high for item in window) == 1:
            highs.append(index)
        if low == min(item[3] for item in window) and sum(item[3] == low for item in window) == 1:
            lows.append(index)
    return highs, lows


def _pair_swings(primary: list[int], reference: list[int], max_gap: int) -> list[tuple[int, int]]:
    """Greedily pair swings in time order without reusing a reference pivot."""
    pairs: list[tuple[int, int]] = []
    next_reference = 0
    for primary_index in primary:
        candidates = [
            (abs(reference[j] - primary_index), j)
            for j in range(next_reference, len(reference))
            if abs(reference[j] - primary_index) <= max_gap
        ]
        if not candidates:
            continue
        _, selected = min(candidates)
        pairs.append((primary_index, reference[selected]))
        next_reference = selected + 1
    return pairs


def detect_smt_divergence(
    primary_candles: list[dict[str, Any]],
    reference_candles: list[dict[str, Any]],
    *,
    primary_symbol: str = "EURUSD",
    reference_symbol: str = "GBPUSD",
    correlation: Correlation = "POSITIVE",
    left_bars: int = 2,
    right_bars: int = 2,
    max_index_gap: int = 2,
) -> list[SMTDivergenceEvent]:
    """Detect confirmed SMT divergence using exact timestamp intersections.

    Positive correlation compares highs with highs and lows with lows. Inverse
    correlation compares primary highs with reference lows, and vice versa.
    Event indices refer to the aligned stream; confirmation waits for right_bars
    after the later swing. Only high/low/timestamp fields are required.
    """
    if correlation not in ("POSITIVE", "INVERSE"):
        raise ValueError("correlation must be POSITIVE or INVERSE")
    for name, value in (
        ("left_bars", left_bars),
        ("right_bars", right_bars),
        ("max_index_gap", max_index_gap),
    ):
        if type(value) is not int or value < (0 if name == "max_index_gap" else 1):
            raise ValueError(f"{name} must be a valid non-negative integer")
    if not isinstance(primary_symbol, str) or not primary_symbol.strip():
        raise ValueError("primary_symbol must be a non-empty string")
    if not isinstance(reference_symbol, str) or not reference_symbol.strip():
        raise ValueError("reference_symbol must be a non-empty string")

    primary = _validate_stream(primary_candles, "primary")
    reference = _validate_stream(reference_candles, "reference")
    reference_by_time = {item[0]: item for item in reference}
    aligned_primary = [item for item in primary if item[0] in reference_by_time]
    aligned_reference = [reference_by_time[item[0]] for item in aligned_primary]
    minimum = left_bars + right_bars + 3
    if len(aligned_primary) < minimum:
        return []

    p_highs, p_lows = _find_swings(aligned_primary, left_bars, right_bars)
    r_highs, r_lows = _find_swings(aligned_reference, left_bars, right_bars)
    events: list[SMTDivergenceEvent] = []

    def emit(
        primary_swings: list[int],
        reference_swings: list[int],
        direction: Direction,
        primary_values: tuple[int, ...],
        reference_values: tuple[int, ...],
        predicate: Callable[[float, float, float, float], bool],
    ) -> None:
        pairs = _pair_swings(primary_swings, reference_swings, max_index_gap)
        for (p_prev, r_prev), (p_curr, r_curr) in zip(pairs, pairs[1:], strict=False):
            if p_curr <= p_prev or r_curr <= r_prev:
                continue
            p1 = aligned_primary[p_prev][primary_values[0]]
            p2 = aligned_primary[p_curr][primary_values[0]]
            r1 = aligned_reference[r_prev][reference_values[0]]
            r2 = aligned_reference[r_curr][reference_values[0]]
            if not predicate(p1, p2, r1, r2):
                continue
            confirm_index = max(p_curr, r_curr) + right_bars
            if confirm_index >= len(aligned_primary):
                continue
            events.append(
                SMTDivergenceEvent(
                    index=confirm_index,
                    timestamp=aligned_primary[confirm_index][1],
                    direction=direction,
                    primary_symbol=primary_symbol,
                    reference_symbol=reference_symbol,
                    correlation=correlation,
                    primary_prev_price=p1,
                    primary_curr_price=p2,
                    reference_prev_price=r1,
                    reference_curr_price=r2,
                )
            )

    if correlation == "POSITIVE":
        emit(
            p_highs,
            r_highs,
            "BEARISH_SMT",
            (2,),
            (2,),
            lambda p1, p2, r1, r2: (p2 > p1 and r2 < r1) or (p2 < p1 and r2 > r1),
        )
        emit(
            p_lows,
            r_lows,
            "BULLISH_SMT",
            (3,),
            (3,),
            lambda p1, p2, r1, r2: (p2 < p1 and r2 > r1) or (p2 > p1 and r2 < r1),
        )
    else:
        emit(
            p_highs,
            r_lows,
            "BEARISH_SMT",
            (2,),
            (3,),
            lambda p1, p2, r1, r2: p2 > p1 and r2 > r1,
        )
        emit(
            p_lows,
            r_highs,
            "BULLISH_SMT",
            (3,),
            (2,),
            lambda p1, p2, r1, r2: p2 < p1 and r2 < r1,
        )

    events.sort(key=lambda event: (event.index, event.direction))
    return events
