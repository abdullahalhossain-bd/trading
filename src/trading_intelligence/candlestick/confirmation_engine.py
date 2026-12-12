"""Unified directional candlestick evidence engine (not a standalone trade signal)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

from .displacement import DisplacementSignal, detect_displacement
from .engulfing import EngulfingSignal, detect_engulfing
from .inside_bar_compression import CompressionSignal, detect_inside_bar_compression
from .sweep_rejection import SweepRejectionSignal, detect_sweep_rejection


@dataclass(frozen=True)
class Candle:
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass(frozen=True)
class CandlestickConfirmationResult:
    bar_index: int
    sweep_rejection: SweepRejectionSignal | None
    displacement: DisplacementSignal | None
    engulfing: EngulfingSignal | None
    compression: CompressionSignal | None
    bias: str | None
    confidence_score: float


def compute_atr(candles: Sequence[Candle], period: int = 14) -> list[float]:
    if period < 1:
        raise ValueError("period must be at least 1")
    true_ranges: list[float] = []
    for i, candle in enumerate(candles):
        previous_close = candles[i - 1].close if i else candle.close
        true_ranges.append(
            max(
                candle.high - candle.low,
                abs(candle.high - previous_close),
                abs(candle.low - previous_close),
            )
        )
    return [
        sum(true_ranges[max(0, i - period + 1) : i + 1])
        / len(true_ranges[max(0, i - period + 1) : i + 1])
        for i in range(len(true_ranges))
    ]


def evaluate_candlestick_confirmations(
    candles: Sequence[Candle],
    bar_index: int,
    liquidity_level: float | None = None,
    poi_zone: tuple[float, float] | None = None,
    atr_period: int = 14,
) -> CandlestickConfirmationResult:
    if not candles or not 0 <= bar_index < len(candles):
        raise ValueError("bar_index must identify an existing candle")
    for i, candle in enumerate(candles):
        values = (candle.open, candle.high, candle.low, candle.close)
        if not all(isfinite(v) for v in values):
            raise ValueError(f"candles[{i}] contains a non-finite OHLC value")
        if candle.high < max(candle.open, candle.close, candle.low) or candle.low > min(
            candle.open, candle.close, candle.high
        ):
            raise ValueError(f"candles[{i}] has inconsistent OHLC values")

    atr = compute_atr(candles[: bar_index + 1], atr_period)[-1]
    current = candles[bar_index]
    sweep = detect_sweep_rejection(current, bar_index, liquidity_level=liquidity_level)
    displacement = detect_displacement(current, bar_index, atr)
    engulfing = (
        detect_engulfing(candles[bar_index - 1], current, bar_index, poi_zone)
        if bar_index > 0
        else None
    )
    compression = detect_inside_bar_compression(candles, bar_index, atr)

    bull = 0.0
    bear = 0.0
    if sweep:
        if sweep.direction == "BULLISH":
            bull += 0.35
        else:
            bear += 0.35
    if displacement:
        if displacement.direction == "BULLISH":
            bull += 0.30
        else:
            bear += 0.30
    if engulfing:
        if engulfing.direction == "BULLISH":
            bull += 0.25
        else:
            bear += 0.25
    if compression:
        if bull > bear:
            bull += 0.10
        elif bear > bull:
            bear += 0.10

    bias = "BULLISH" if bull > bear else "BEARISH" if bear > bull else None
    confidence = min(1.0, round(max(bull, bear), 2))
    return CandlestickConfirmationResult(
        bar_index,
        sweep,
        displacement,
        engulfing,
        compression,
        bias,
        confidence,
    )
