"""Liquidity sweep and rejection wick detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class CandleLike(Protocol):
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class SweepRejectionSignal:
    bar_index: int
    direction: str
    wick_ratio: float
    body_ratio: float
    swept_level: float | None
    level_reclaimed: bool


def detect_sweep_rejection(
    candle: CandleLike,
    bar_index: int,
    min_wick_ratio: float = 0.60,
    max_body_ratio: float = 0.35,
    liquidity_level: float | None = None,
) -> SweepRejectionSignal | None:
    total_range = candle.high - candle.low
    if total_range <= 0 or min_wick_ratio <= 0 or max_body_ratio < 0:
        return None
    body_ratio = abs(candle.close - candle.open) / total_range
    if body_ratio > max_body_ratio:
        return None
    upper = candle.high - max(candle.open, candle.close)
    lower = min(candle.open, candle.close) - candle.low
    lower_ratio, upper_ratio = lower / total_range, upper / total_range

    if lower_ratio >= min_wick_ratio and lower_ratio > upper_ratio:
        reclaimed = liquidity_level is None or (candle.low < liquidity_level < candle.close)
        if not reclaimed:
            return None
        return SweepRejectionSignal(
            bar_index,
            "BULLISH",
            round(lower_ratio, 3),
            round(body_ratio, 3),
            liquidity_level,
            True,
        )
    if upper_ratio >= min_wick_ratio and upper_ratio > lower_ratio:
        reclaimed = liquidity_level is None or (candle.close < liquidity_level < candle.high)
        if not reclaimed:
            return None
        return SweepRejectionSignal(
            bar_index,
            "BEARISH",
            round(upper_ratio, 3),
            round(body_ratio, 3),
            liquidity_level,
            True,
        )
    return None
