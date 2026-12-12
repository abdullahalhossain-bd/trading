"""Premium/discount dealing-range analysis and OTE evaluation.

Prices are evaluated against a user-supplied dealing range. This module is
deterministic and does not infer swing points or establish the range itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Trend = Literal["BULLISH", "BEARISH"]
TradeAction = Literal["BUY", "SELL"]


@dataclass(frozen=True, slots=True)
class DealingRangeLevels:
    """Key equilibrium and optimal-trade-entry levels for a dealing range."""

    trend: Trend
    range_low: float
    range_high: float
    equilibrium_50: float
    ote_618: float
    ote_705_sweet_spot: float
    ote_786: float

    @property
    def ote_zone(self) -> tuple[float, float]:
        """Return the OTE boundaries in ascending price order."""
        return (min(self.ote_618, self.ote_786), max(self.ote_618, self.ote_786))


@dataclass(frozen=True, slots=True)
class PriceZoneEvaluation:
    """Classification of a price relative to its dealing range."""

    current_price: float
    zone: str
    retracement_ratio: float
    in_ote: bool
    high_probability_buy: bool
    high_probability_sell: bool
    levels: DealingRangeLevels


def _finite_number(value: float, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def compute_dealing_range(
    range_low: float,
    range_high: float,
    trend: Trend,
) -> DealingRangeLevels:
    """Calculate EQ and directional OTE levels for a confirmed dealing range.

    For a bullish range, OTE retracement levels are measured down from the
    range high. For a bearish range, OTE retracement levels are measured up
    from the range low.
    """
    low = _finite_number(range_low, "range_low")
    high = _finite_number(range_high, "range_high")
    if high <= low:
        raise ValueError("range_high must be greater than range_low")
    if trend not in ("BULLISH", "BEARISH"):
        raise ValueError("trend must be 'BULLISH' or 'BEARISH'")

    span = high - low
    if trend == "BULLISH":
        ote_618 = high - span * 0.618
        ote_705 = high - span * 0.705
        ote_786 = high - span * 0.786
    else:
        ote_618 = low + span * 0.618
        ote_705 = low + span * 0.705
        ote_786 = low + span * 0.786

    return DealingRangeLevels(
        trend=trend,
        range_low=low,
        range_high=high,
        equilibrium_50=round(low + span * 0.5, 6),
        ote_618=round(ote_618, 6),
        ote_705_sweet_spot=round(ote_705, 6),
        ote_786=round(ote_786, 6),
    )


def evaluate_price_in_dealing_range(
    current_price: float,
    levels: DealingRangeLevels,
    eq_tolerance_pct: float = 0.01,
) -> PriceZoneEvaluation:
    """Classify price as premium, discount, equilibrium, or outside the range.

    eq_tolerance_pct is a fraction of the range span (0.01 means 1%).
    """
    price = _finite_number(current_price, "current_price")
    tolerance_pct = _finite_number(eq_tolerance_pct, "eq_tolerance_pct")
    if tolerance_pct < 0:
        raise ValueError("eq_tolerance_pct must be non-negative")
    if levels.trend not in ("BULLISH", "BEARISH"):
        raise ValueError("levels.trend must be 'BULLISH' or 'BEARISH'")
    span = levels.range_high - levels.range_low
    if not math.isfinite(span) or span <= 0:
        raise ValueError("levels must contain a valid dealing range")

    if price > levels.range_high:
        zone = "OUT_OF_RANGE_ABOVE"
    elif price < levels.range_low:
        zone = "OUT_OF_RANGE_BELOW"
    else:
        tolerance = span * tolerance_pct
        if abs(price - levels.equilibrium_50) <= tolerance:
            zone = "EQUILIBRIUM"
        elif price > levels.equilibrium_50:
            zone = "PREMIUM"
        else:
            zone = "DISCOUNT"

    if levels.trend == "BULLISH":
        retracement_ratio = (levels.range_high - price) / span
    else:
        retracement_ratio = (price - levels.range_low) / span

    ote_low, ote_high = levels.ote_zone
    in_ote = ote_low <= price <= ote_high
    return PriceZoneEvaluation(
        current_price=price,
        zone=zone,
        retracement_ratio=round(retracement_ratio, 6),
        in_ote=in_ote,
        high_probability_buy=levels.trend == "BULLISH" and zone == "DISCOUNT",
        high_probability_sell=levels.trend == "BEARISH" and zone == "PREMIUM",
        levels=levels,
    )


def is_trade_aligned_with_premium_discount(
    current_price: float,
    range_low: float,
    range_high: float,
    trend: Trend,
    action: TradeAction,
    require_ote: bool = False,
    eq_tolerance_pct: float = 0.01,
) -> tuple[bool, PriceZoneEvaluation]:
    """Return whether a BUY/SELL agrees with trend and premium/discount context."""
    if action not in ("BUY", "SELL"):
        raise ValueError("action must be 'BUY' or 'SELL'")

    levels = compute_dealing_range(range_low, range_high, trend)
    evaluation = evaluate_price_in_dealing_range(
        current_price,
        levels,
        eq_tolerance_pct=eq_tolerance_pct,
    )
    aligned = (
        evaluation.high_probability_buy
        if action == "BUY"
        else evaluation.high_probability_sell
    )
    if require_ote:
        aligned = aligned and evaluation.in_ote
    return aligned, evaluation
