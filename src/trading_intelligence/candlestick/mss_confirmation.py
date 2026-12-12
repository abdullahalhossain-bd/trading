"""Adapter that requires aligned candle displacement for existing MSS events."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .confirmation_engine import Candle
from .displacement import detect_displacement


def confirm_mss_with_candlestick_displacement(
    candles: Sequence[Candle],
    mss_event: dict[str, Any],
    *,
    min_body_ratio: float = 0.70,
    min_atr_multiple: float = 1.5,
    atr_period: int = 14,
) -> dict[str, Any]:
    """Return an annotated copy of an MSS event; never mutates or invents MSS events.

    The event must point to an existing candle and its direction must match a
    qualifying displacement candle. This is a confirmation filter, not an MSS detector.
    """
    index = mss_event.get("index")
    direction = mss_event.get("direction")
    if not isinstance(index, int) or not 0 <= index < len(candles):
        raise ValueError("MSS event index must identify an existing candle")
    if direction not in {"BULLISH_MSS", "BEARISH_MSS"}:
        raise ValueError("MSS event direction must be BULLISH_MSS or BEARISH_MSS")
    if atr_period < 1:
        raise ValueError("atr_period must be at least 1")

    history = candles[: index + 1]
    true_ranges: list[float] = []
    for i, candle in enumerate(history):
        previous_close = history[i - 1].close if i else candle.close
        true_ranges.append(
            max(
                candle.high - candle.low,
                abs(candle.high - previous_close),
                abs(candle.low - previous_close),
            )
        )
    atr = sum(true_ranges[-atr_period:]) / len(true_ranges[-atr_period:])
    signal = detect_displacement(
        candles[index],
        index,
        atr,
        min_body_ratio=min_body_ratio,
        min_atr_multiple=min_atr_multiple,
    )
    expected = "BULLISH" if direction == "BULLISH_MSS" else "BEARISH"
    confirmed = signal is not None and signal.direction == expected
    return {
        **mss_event,
        "candlestick_displacement_confirmed": confirmed,
        "candlestick_displacement": (
            {
                "direction": signal.direction,
                "body_ratio": signal.body_ratio,
                "atr_multiple": signal.atr_multiple,
            }
            if signal
            else None
        ),
        "candlestick_filter_status": "confirmed" if confirmed else "rejected",
        "interpretation_status": "ohlc_derived_unverified",
    }
