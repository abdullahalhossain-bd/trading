"""Detect SMC breaker and mitigation blocks from confirmed order-block candidates."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class OrderBlockInput:
    """An order-block zone and whether a qualifying sweep preceded its origin."""

    ob_index: int
    kind: Literal["BULLISH_OB", "BEARISH_OB"]
    zone_low: float
    zone_high: float
    had_liquidity_sweep: bool


@dataclass(frozen=True, slots=True)
class FlippedBlockEvent:
    """An invalidated order block with flipped polarity and optional retest."""

    block_type: Literal["BREAKER_BLOCK", "MITIGATION_BLOCK"]
    polarity: Literal["BULLISH", "BEARISH"]
    ob_index: int
    break_index: int
    zone_low: float
    zone_high: float
    had_liquidity_sweep: bool
    retested: bool = False
    retest_index: int | None = None


def detect_breaker_and_mitigation_blocks(
    candles: list[dict[str, Any]],
    order_blocks: list[OrderBlockInput],
) -> list[FlippedBlockEvent]:
    """Detect body-close invalidation and the first subsequent zone retest.

    Bullish OBs flip bearish on a close below zone_low. Bearish OBs flip
    bullish on a close above zone_high. A prior qualifying liquidity sweep
    classifies the flipped block as a breaker; otherwise it is a mitigation
    block. Only candles after the OB origin and break are considered.
    """
    if not isinstance(candles, list):
        raise ValueError("candles must be a list")
    if not isinstance(order_blocks, list):
        raise ValueError("order_blocks must be a list")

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

    results: list[FlippedBlockEvent] = []
    for ob in order_blocks:
        if not isinstance(ob, OrderBlockInput):
            raise ValueError("order_blocks entries must be OrderBlockInput instances")
        if type(ob.ob_index) is not int or not 0 <= ob.ob_index < len(normalized):
            raise ValueError("ob_index must reference an existing candle")
        if ob.kind not in ("BULLISH_OB", "BEARISH_OB"):
            raise ValueError("kind must be 'BULLISH_OB' or 'BEARISH_OB'")
        if type(ob.had_liquidity_sweep) is not bool:
            raise ValueError("had_liquidity_sweep must be a bool")
        try:
            zone_low = float(ob.zone_low)
            zone_high = float(ob.zone_high)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("order-block zone bounds must be finite numbers") from exc
        if not isfinite(zone_low) or not isfinite(zone_high) or zone_high <= zone_low:
            raise ValueError("zone_high must be finite and greater than zone_low")

        break_index: int | None = None
        polarity: Literal["BULLISH", "BEARISH"] | None = None
        for index in range(ob.ob_index + 1, len(normalized)):
            close_price = normalized[index]["close"]
            if ob.kind == "BULLISH_OB" and close_price < zone_low:
                break_index = index
                polarity = "BEARISH"
                break
            if ob.kind == "BEARISH_OB" and close_price > zone_high:
                break_index = index
                polarity = "BULLISH"
                break

        if break_index is None or polarity is None:
            continue

        retest_index = next(
            (
                index
                for index in range(break_index + 1, len(normalized))
                if normalized[index]["low"] <= zone_high
                and normalized[index]["high"] >= zone_low
            ),
            None,
        )
        results.append(
            FlippedBlockEvent(
                block_type="BREAKER_BLOCK" if ob.had_liquidity_sweep else "MITIGATION_BLOCK",
                polarity=polarity,
                ob_index=ob.ob_index,
                break_index=break_index,
                zone_low=zone_low,
                zone_high=zone_high,
                had_liquidity_sweep=ob.had_liquidity_sweep,
                retested=retest_index is not None,
                retest_index=retest_index,
            )
        )

    return results
