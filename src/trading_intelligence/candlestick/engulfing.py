"""Engulfing entry confirmation, optionally constrained to an FVG/OB POI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class CandleLike(Protocol):
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class EngulfingSignal:
    bar_index: int
    direction: str
    engulf_ratio: float
    in_poi_zone: bool


def detect_engulfing(
    prev_candle: CandleLike,
    curr_candle: CandleLike,
    bar_index: int,
    poi_zone: tuple[float, float] | None = None,
    min_body_ratio: float = 0.50,
) -> EngulfingSignal | None:
    prev_body = abs(prev_candle.close - prev_candle.open)
    curr_body = abs(curr_candle.close - curr_candle.open)
    curr_range = curr_candle.high - curr_candle.low
    if prev_body <= 0 or curr_range <= 0 or curr_body / curr_range < min_body_ratio:
        return None
    in_zone = True
    if poi_zone is not None:
        low, high = sorted(poi_zone)
        in_zone = curr_candle.low <= high and curr_candle.high >= low
        if not in_zone:
            return None
    if (
        prev_candle.close < prev_candle.open
        and curr_candle.close > curr_candle.open
        and curr_candle.close >= prev_candle.open
        and curr_candle.open <= prev_candle.close
    ):
        return EngulfingSignal(bar_index, "BULLISH", round(curr_body / prev_body, 2), in_zone)
    if (
        prev_candle.close > prev_candle.open
        and curr_candle.close < curr_candle.open
        and curr_candle.close <= prev_candle.open
        and curr_candle.open >= prev_candle.close
    ):
        return EngulfingSignal(bar_index, "BEARISH", round(curr_body / prev_body, 2), in_zone)
    return None
