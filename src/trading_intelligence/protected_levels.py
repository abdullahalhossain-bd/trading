from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, Literal


Trend = Literal["BULLISH", "BEARISH", "NEUTRAL"]
LevelKind = Literal["PROTECTED_LOW", "PROTECTED_HIGH"]
ShiftDirection = Literal["BEARISH_SHIFT", "BULLISH_SHIFT"]


@dataclass(frozen=True)
class ProtectedLevel:
    kind: LevelKind
    price: float
    origin_index: int
    bos_index: int
    bos_broken_level: float


@dataclass(frozen=True)
class TrendShiftEvent:
    index: int
    direction: ShiftDirection
    broken_protected_price: float
    break_close: float
    origin_index: int


def _validate_candles(candles: list[dict[str, Any]]) -> None:
    if not candles:
        raise ValueError("candles must not be empty.")
    for index, candle in enumerate(candles):
        try:
            values = {
                key: float(candle[key]) for key in ("open", "high", "low", "close")
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"candle {index} must contain numeric OHLC values.") from exc
        if not all(isfinite(value) for value in values.values()):
            raise ValueError(f"candle {index} contains non-finite OHLC values.")
        if (
            values["low"] > min(values["open"], values["close"])
            or values["high"] < max(values["open"], values["close"])
            or values["low"] > values["high"]
        ):
            raise ValueError(f"candle {index} has inconsistent OHLC values.")
        if "timestamp" not in candle:
            raise ValueError(f"candle {index} is missing timestamp.")


def _find_confirmed_swings(
    candles: list[dict[str, Any]], left_bars: int, right_bars: int
) -> tuple[dict[int, tuple[int, float]], dict[int, tuple[int, float]]]:
    """Map confirmation index to (extreme index, price); ties are not pivots."""
    high_swings: dict[int, tuple[int, float]] = {}
    low_swings: dict[int, tuple[int, float]] = {}
    for index in range(left_bars, len(candles) - right_bars):
        window = candles[index - left_bars : index + right_bars + 1]
        high = float(candles[index]["high"])
        low = float(candles[index]["low"])
        if sum(float(item["high"]) == high for item in window) == 1:
            high_swings[index + right_bars] = (index, high)
        if sum(float(item["low"]) == low for item in window) == 1:
            low_swings[index + right_bars] = (index, low)
    return high_swings, low_swings


def analyze_protected_levels(
    candles: list[dict[str, Any]],
    *,
    left_bars: int = 3,
    right_bars: int = 3,
) -> dict[str, Any]:
    """Detect close-confirmed BOS, protected levels, and protected-level trend shifts.

    Swing points become eligible only at their right-bar confirmation index.
    An opposite swing break alone does not reverse an established trend: the
    active protected level must be broken by candle close.
    """
    if left_bars < 1 or right_bars < 1:
        raise ValueError("left_bars and right_bars must be at least 1.")
    _validate_candles(candles)

    high_swings, low_swings = _find_confirmed_swings(
        candles, left_bars=left_bars, right_bars=right_bars
    )
    trend: Trend = "NEUTRAL"
    active_swing_high: tuple[int, float] | None = None
    active_swing_low: tuple[int, float] | None = None
    broken_high_indices: set[int] = set()
    broken_low_indices: set[int] = set()
    protected_low: ProtectedLevel | None = None
    protected_high: ProtectedLevel | None = None
    bos_events: list[dict[str, Any]] = []
    trend_shifts: list[TrendShiftEvent] = []

    for index, candle in enumerate(candles):
        if index in high_swings:
            active_swing_high = high_swings[index]
        if index in low_swings:
            active_swing_low = low_swings[index]
        close = float(candle["close"])

        # A protected-level break has priority over any new swing-break event.
        if trend == "BULLISH" and protected_low is not None and close < protected_low.price:
            broken_level = protected_low
            trend_shifts.append(
                TrendShiftEvent(
                    index=index,
                    direction="BEARISH_SHIFT",
                    broken_protected_price=broken_level.price,
                    break_close=close,
                    origin_index=broken_level.origin_index,
                )
            )
            leg_start = broken_level.origin_index
            origin_index = max(
                range(leg_start, index + 1),
                key=lambda item: float(candles[item]["high"]),
            )
            protected_high = ProtectedLevel(
                kind="PROTECTED_HIGH",
                price=float(candles[origin_index]["high"]),
                origin_index=origin_index,
                bos_index=index,
                bos_broken_level=broken_level.price,
            )
            protected_low = None
            trend = "BEARISH"
            active_swing_high = None
            active_swing_low = None
            continue

        if trend == "BEARISH" and protected_high is not None and close > protected_high.price:
            broken_level = protected_high
            trend_shifts.append(
                TrendShiftEvent(
                    index=index,
                    direction="BULLISH_SHIFT",
                    broken_protected_price=broken_level.price,
                    break_close=close,
                    origin_index=broken_level.origin_index,
                )
            )
            leg_start = broken_level.origin_index
            origin_index = min(
                range(leg_start, index + 1),
                key=lambda item: float(candles[item]["low"]),
            )
            protected_low = ProtectedLevel(
                kind="PROTECTED_LOW",
                price=float(candles[origin_index]["low"]),
                origin_index=origin_index,
                bos_index=index,
                bos_broken_level=broken_level.price,
            )
            protected_high = None
            trend = "BULLISH"
            active_swing_high = None
            active_swing_low = None
            continue

        # Only continuation BOS (or the first BOS from neutral) establishes
        # or updates trend. An opposite minor swing break is not a trend shift.
        if trend in {"NEUTRAL", "BULLISH"} and active_swing_high is not None:
            swing_index, swing_price = active_swing_high
            if swing_index not in broken_high_indices and close > swing_price:
                leg_start = swing_index
                origin_index = (
                    active_swing_low[0]
                    if active_swing_low is not None
                    and active_swing_low[0] < swing_index
                    else min(
                        range(leg_start, index + 1),
                        key=lambda item: float(candles[item]["low"]),
                    )
                )
                protected_low = ProtectedLevel(
                    kind="PROTECTED_LOW",
                    price=float(candles[origin_index]["low"]),
                    origin_index=origin_index,
                    bos_index=index,
                    bos_broken_level=swing_price,
                )
                protected_high = None
                trend = "BULLISH"
                broken_high_indices.add(swing_index)
                bos_events.append(
                    {
                        "index": index,
                        "timestamp": candle["timestamp"],
                        "direction": "BULLISH_BOS",
                        "broken_swing_index": swing_index,
                        "broken_swing_high": swing_price,
                        "new_protected_low": protected_low.price,
                        "protected_origin_index": origin_index,
                        "break_basis": "candle_close",
                    }
                )
                active_swing_high = None
                active_swing_low = None
                continue

        if trend in {"NEUTRAL", "BEARISH"} and active_swing_low is not None:
            swing_index, swing_price = active_swing_low
            if swing_index not in broken_low_indices and close < swing_price:
                leg_start = swing_index
                origin_index = (
                    active_swing_high[0]
                    if active_swing_high is not None
                    and active_swing_high[0] < swing_index
                    else max(
                        range(leg_start, index + 1),
                        key=lambda item: float(candles[item]["high"]),
                    )
                )
                protected_high = ProtectedLevel(
                    kind="PROTECTED_HIGH",
                    price=float(candles[origin_index]["high"]),
                    origin_index=origin_index,
                    bos_index=index,
                    bos_broken_level=swing_price,
                )
                protected_low = None
                trend = "BEARISH"
                broken_low_indices.add(swing_index)
                bos_events.append(
                    {
                        "index": index,
                        "timestamp": candle["timestamp"],
                        "direction": "BEARISH_BOS",
                        "broken_swing_index": swing_index,
                        "broken_swing_low": swing_price,
                        "new_protected_high": protected_high.price,
                        "protected_origin_index": origin_index,
                        "break_basis": "candle_close",
                    }
                )
                active_swing_low = None
                active_swing_high = None

    return {
        "schema_version": "protected_levels_v1",
        "source": "supplied_ohlc",
        "lookahead_used": False,
        "parameters": {"left_bars": left_bars, "right_bars": right_bars},
        "current_trend": trend,
        "protected_low": asdict(protected_low) if protected_low else None,
        "protected_high": asdict(protected_high) if protected_high else None,
        "bos_events": bos_events,
        "trend_shifts": [asdict(event) for event in trend_shifts],
        "limitations": [
            "Swing points are usable only after right-side confirmation bars.",
            "Trend shifts require a candle close beyond the active protected level.",
            "Opposite internal swing breaks are not treated as trend shifts.",
            "This is an OHLC-derived SMC heuristic and requires labeled chart validation.",
            "It does not generate entries, exits, position sizes, or trade instructions.",
        ],
    }
