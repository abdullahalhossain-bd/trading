"""Detect inversion fair-value gaps and balanced price ranges from OHLC data."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class FVGZone:
    """A three-candle fair-value-gap price zone."""

    index: int
    kind: Literal["BULLISH_FVG", "BEARISH_FVG"]
    gap_low: float
    gap_high: float


@dataclass(frozen=True, slots=True)
class InversionFVGEvent:
    """An FVG invalidated by a candle close and flipped into an IFVG."""

    fvg_index: int
    inversion_index: int
    flipped_polarity: Literal["BULLISH_IFVG", "BEARISH_IFVG"]
    zone_low: float
    zone_high: float
    retested: bool = False
    retest_index: int | None = None


@dataclass(frozen=True, slots=True)
class BalancedPriceRange:
    """The overlapping price interval of opposing bullish and bearish FVGs."""

    bullish_fvg_index: int
    bearish_fvg_index: int
    overlap_low: float
    overlap_high: float
    dominant_bias: Literal["BULLISH", "BEARISH"]


def _validate_candles(candles: list[dict[str, Any]]) -> list[dict[str, float]]:
    if not isinstance(candles, list):
        raise ValueError("candles must be a list")
    normalized: list[dict[str, float]] = []
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise ValueError(f"candles[{index}] must be an object")
        values: dict[str, float] = {}
        for field in ("open", "high", "low", "close"):
            try:
                raw = candle[field]
                if isinstance(raw, bool):
                    raise TypeError
                value = float(raw)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"candles[{index}].{field} must be numeric") from exc
            if not isfinite(value):
                raise ValueError(f"candles[{index}].{field} must be finite")
            values[field] = value
        if values["high"] < max(values["open"], values["close"], values["low"]):
            raise ValueError(f"candles[{index}] has inconsistent OHLC values")
        if values["low"] > min(values["open"], values["close"], values["high"]):
            raise ValueError(f"candles[{index}] has inconsistent OHLC values")
        normalized.append(values)
    return normalized


def _validate_fvgs(fvgs: list[FVGZone], candle_count: int | None = None) -> None:
    if not isinstance(fvgs, list):
        raise ValueError("fvgs must be a list")
    for fvg in fvgs:
        if not isinstance(fvg, FVGZone):
            raise ValueError("fvgs entries must be FVGZone instances")
        if type(fvg.index) is not int or fvg.index < 0:
            raise ValueError("FVG index must be a non-negative integer")
        if candle_count is not None and fvg.index >= candle_count:
            raise ValueError("FVG index must reference an existing candle")
        if fvg.kind not in ("BULLISH_FVG", "BEARISH_FVG"):
            raise ValueError("FVG kind must be BULLISH_FVG or BEARISH_FVG")
        if (
            isinstance(fvg.gap_low, bool)
            or isinstance(fvg.gap_high, bool)
            or not isfinite(float(fvg.gap_low))
            or not isfinite(float(fvg.gap_high))
            or fvg.gap_high <= fvg.gap_low
        ):
            raise ValueError("FVG bounds must be finite and gap_high must exceed gap_low")


def detect_fvgs(
    candles: list[dict[str, Any]], *, min_gap_size: float = 0.0
) -> list[FVGZone]:
    """Detect three-candle FVGs; the middle candle must agree with gap direction."""
    normalized = _validate_candles(candles)
    if isinstance(min_gap_size, bool):
        raise ValueError("min_gap_size must be a finite non-negative number")
    try:
        threshold = float(min_gap_size)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("min_gap_size must be a finite non-negative number") from exc
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("min_gap_size must be a finite non-negative number")

    fvgs: list[FVGZone] = []
    for index in range(2, len(normalized)):
        first = normalized[index - 2]
        middle = normalized[index - 1]
        current = normalized[index]
        if (
            current["low"] - first["high"] > threshold
            and middle["close"] > middle["open"]
        ):
            fvgs.append(
                FVGZone(index, "BULLISH_FVG", first["high"], current["low"])
            )
        elif (
            first["low"] - current["high"] > threshold
            and middle["close"] < middle["open"]
        ):
            fvgs.append(
                FVGZone(index, "BEARISH_FVG", current["high"], first["low"])
            )
    return fvgs


def detect_inversion_fvgs(
    candles: list[dict[str, Any]], fvgs: list[FVGZone] | None = None
) -> list[InversionFVGEvent]:
    """Detect close-based FVG invalidation and the first subsequent zone retest."""
    normalized = _validate_candles(candles)
    zones = detect_fvgs(candles) if fvgs is None else fvgs
    _validate_fvgs(zones, len(normalized))
    events: list[InversionFVGEvent] = []

    for fvg in zones:
        inversion_index: int | None = None
        polarity: Literal["BULLISH_IFVG", "BEARISH_IFVG"] | None = None
        for index in range(fvg.index + 1, len(normalized)):
            close_price = normalized[index]["close"]
            if fvg.kind == "BULLISH_FVG" and close_price < fvg.gap_low:
                inversion_index = index
                polarity = "BEARISH_IFVG"
                break
            if fvg.kind == "BEARISH_FVG" and close_price > fvg.gap_high:
                inversion_index = index
                polarity = "BULLISH_IFVG"
                break
        if inversion_index is None or polarity is None:
            continue

        retest_index = next(
            (
                index
                for index in range(inversion_index + 1, len(normalized))
                if normalized[index]["low"] <= fvg.gap_high
                and normalized[index]["high"] >= fvg.gap_low
            ),
            None,
        )
        events.append(
            InversionFVGEvent(
                fvg_index=fvg.index,
                inversion_index=inversion_index,
                flipped_polarity=polarity,
                zone_low=fvg.gap_low,
                zone_high=fvg.gap_high,
                retested=retest_index is not None,
                retest_index=retest_index,
            )
        )
    return events


def detect_balanced_price_ranges(
    fvgs: list[FVGZone],
) -> list[BalancedPriceRange]:
    """Find positive-area overlaps between opposing FVGs.

    The FVG formed later determines dominant bias. Touching boundaries alone
    do not constitute an overlapping BPR.
    """
    _validate_fvgs(fvgs)
    bulls = [fvg for fvg in fvgs if fvg.kind == "BULLISH_FVG"]
    bears = [fvg for fvg in fvgs if fvg.kind == "BEARISH_FVG"]
    ranges: list[BalancedPriceRange] = []
    for bullish in bulls:
        for bearish in bears:
            if bullish.index == bearish.index:
                continue
            overlap_low = max(bullish.gap_low, bearish.gap_low)
            overlap_high = min(bullish.gap_high, bearish.gap_high)
            if overlap_low >= overlap_high:
                continue
            ranges.append(
                BalancedPriceRange(
                    bullish_fvg_index=bullish.index,
                    bearish_fvg_index=bearish.index,
                    overlap_low=round(overlap_low, 6),
                    overlap_high=round(overlap_high, 6),
                    dominant_bias=(
                        "BULLISH" if bullish.index > bearish.index else "BEARISH"
                    ),
                )
            )
    return ranges
