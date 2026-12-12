"""Detect ICT/SMC Power of Three (Accumulation-Manipulation-Distribution) patterns."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal

PO3Direction = Literal["BULLISH_PO3", "BEARISH_PO3"]


@dataclass(frozen=True, slots=True)
class PO3Event:
    """A confirmed OHLC-derived Power of Three candidate."""

    direction: PO3Direction
    accum_start_index: int
    accum_end_index: int
    accum_low: float
    accum_high: float
    manipulation_index: int
    manipulation_extreme: float
    distribution_index: int
    distribution_close: float


def _number(candle: dict[str, Any], key: str, index: int) -> float:
    value = candle.get(key)
    if isinstance(value, bool):
        raise ValueError(f"candles[{index}].{key} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"candles[{index}].{key} must be a finite number") from exc
    if not isfinite(result):
        raise ValueError(f"candles[{index}].{key} must be a finite number")
    return result


def _validate_candles(
    candles: list[dict[str, Any]],
) -> list[tuple[float, float, float]]:
    if not isinstance(candles, list):
        raise ValueError("candles must be a list")
    validated: list[tuple[float, float, float]] = []
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise ValueError(f"candles[{index}] must be an object")
        high = _number(candle, "high", index)
        low = _number(candle, "low", index)
        close = _number(candle, "close", index)
        if low <= 0 or high < low or not low <= close <= high:
            raise ValueError(f"candles[{index}] has inconsistent OHLC values")
        validated.append((high, low, close))
    return validated


def detect_po3_amd(
    candles: list[dict[str, Any]],
    *,
    accum_bars: int = 6,
    max_accum_range_pct: float = 0.015,
    max_lookahead_bars: int = 24,
) -> list[PO3Event]:
    """Find tight accumulation, a rejected sweep, then a close beyond the opposite edge.

    The accumulation box is a rolling window of the first `accum_bars` candles
    at each candidate start. A bullish manipulation must wick below the box
    and close back at/above its low; bearish manipulation is the mirror image.
    Distribution must occur on a later candle and close beyond the other edge.

    Indices are relative to the supplied candle sequence. Session boundaries and
    the semantic meaning of a session must be supplied by the caller.
    """
    for name, value in (("accum_bars", accum_bars), ("max_lookahead_bars", max_lookahead_bars)):
        minimum = 1 if name == "max_lookahead_bars" else 2
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if isinstance(max_accum_range_pct, bool):
        raise ValueError("max_accum_range_pct must be a finite non-negative number")
    try:
        range_limit = float(max_accum_range_pct)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("max_accum_range_pct must be a finite non-negative number") from exc
    if not isfinite(range_limit) or range_limit < 0:
        raise ValueError("max_accum_range_pct must be a finite non-negative number")

    data = _validate_candles(candles)
    if len(data) < accum_bars + 2:
        return []

    events: list[PO3Event] = []
    start = 0
    while start <= len(data) - accum_bars - 2:
        box = data[start : start + accum_bars]
        accum_high = max(item[0] for item in box)
        accum_low = min(item[1] for item in box)
        if (accum_high - accum_low) / accum_low > range_limit:
            start += 1
            continue

        scan_end = min(len(data), start + accum_bars + max_lookahead_bars)
        manipulation: tuple[str, int, float] | None = None
        event: PO3Event | None = None
        for index in range(start + accum_bars, scan_end):
            high, low, close = data[index]
            low_sweep = low < accum_low and close >= accum_low
            high_sweep = high > accum_high and close <= accum_high

            # A candle sweeping both edges cannot establish an unambiguous Judas side.
            if low_sweep and high_sweep:
                manipulation = ("AMBIGUOUS", index, 0.0)
                break
            if manipulation is None:
                if low_sweep:
                    manipulation = ("LOW", index, low)
                elif high_sweep:
                    manipulation = ("HIGH", index, high)
                continue

            side, manipulation_index, extreme = manipulation
            if side == "LOW" and index > manipulation_index and close > accum_high:
                event = PO3Event(
                    direction="BULLISH_PO3",
                    accum_start_index=start,
                    accum_end_index=start + accum_bars - 1,
                    accum_low=accum_low,
                    accum_high=accum_high,
                    manipulation_index=manipulation_index,
                    manipulation_extreme=extreme,
                    distribution_index=index,
                    distribution_close=close,
                )
                break
            if side == "HIGH" and index > manipulation_index and close < accum_low:
                event = PO3Event(
                    direction="BEARISH_PO3",
                    accum_start_index=start,
                    accum_end_index=start + accum_bars - 1,
                    accum_low=accum_low,
                    accum_high=accum_high,
                    manipulation_index=manipulation_index,
                    manipulation_extreme=extreme,
                    distribution_index=index,
                    distribution_close=close,
                )
                break

        if event is not None:
            events.append(event)
            start = event.distribution_index + 1
        else:
            start += 1

    return events
