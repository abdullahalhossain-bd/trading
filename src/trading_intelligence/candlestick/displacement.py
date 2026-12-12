"""Large-body ATR displacement detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class CandleLike(Protocol):
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class DisplacementSignal:
    bar_index: int
    direction: str
    body_ratio: float
    atr_multiple: float


def detect_displacement(
    candle: CandleLike,
    bar_index: int,
    atr: float,
    min_body_ratio: float = 0.70,
    min_atr_multiple: float = 1.5,
) -> DisplacementSignal | None:
    candle_range = candle.high - candle.low
    if candle_range <= 0 or atr <= 0:
        return None
    body_ratio = abs(candle.close - candle.open) / candle_range
    atr_multiple = candle_range / atr
    if body_ratio < min_body_ratio or atr_multiple < min_atr_multiple:
        return None
    if candle.close == candle.open:
        return None
    return DisplacementSignal(
        bar_index,
        "BULLISH" if candle.close > candle.open else "BEARISH",
        round(body_ratio, 3),
        round(atr_multiple, 2),
    )
