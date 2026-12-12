"""Consecutive inside-bar and low-volatility compression detector."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class CandleLike(Protocol):
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class CompressionSignal:
    mother_bar_index: int
    end_bar_index: int
    inside_bar_count: int
    range_high: float
    range_low: float
    compression_ratio: float


def detect_inside_bar_compression(
    candles: Sequence[CandleLike],
    end_index: int,
    atr: float,
    min_inside_bars: int = 2,
    max_atr_ratio: float = 0.75,
) -> CompressionSignal | None:
    if (
        atr <= 0
        or min_inside_bars < 1
        or end_index >= len(candles)
        or end_index < min_inside_bars
    ):
        return None
    # Search each possible mother bar backwards; all following bars must be inside it.
    for mother_idx in range(end_index - min_inside_bars, -1, -1):
        inside = candles[mother_idx + 1 : end_index + 1]
        if len(inside) < min_inside_bars:
            continue
        mother = candles[mother_idx]
        if all(c.high <= mother.high and c.low >= mother.low for c in inside):
            avg_range = sum(c.high - c.low for c in inside) / len(inside)
            ratio = avg_range / atr
            if ratio <= max_atr_ratio:
                return CompressionSignal(
                    mother_idx,
                    end_index,
                    len(inside),
                    mother.high,
                    mother.low,
                    round(ratio, 3),
                )
    return None
