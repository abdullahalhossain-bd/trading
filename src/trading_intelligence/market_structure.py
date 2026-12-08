from __future__ import annotations

from datetime import datetime
from math import isfinite
from typing import Any


def _parse_timestamp(value: Any, index: int) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"candles[{index}].timestamp must be a non-empty ISO-8601 string.")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"candles[{index}].timestamp must be ISO-8601.") from exc


def _detect_structure_breaks(
    candles: list[dict[str, Any]], pivots: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Detect close-based BOS/CHoCH only after each pivot is confirmed."""
    pivots_by_confirmation: dict[int, list[dict[str, Any]]] = {}
    for pivot in pivots:
        pivots_by_confirmation.setdefault(pivot["confirmed_at_index"], []).append(pivot)

    active_levels: dict[str, dict[str, Any] | None] = {"high": None, "low": None}
    consumed_pivots: set[int] = set()
    trend: str | None = None
    events: list[dict[str, Any]] = []

    for index, candle in enumerate(candles):
        for pivot in pivots_by_confirmation.get(index, []):
            active_levels[pivot["pivot_type"]] = pivot

        high_pivot = active_levels["high"]
        low_pivot = active_levels["low"]
        bullish_break = (
            high_pivot is not None
            and high_pivot["pivot_index"] not in consumed_pivots
            and candle["close"] > high_pivot["price"]
        )
        bearish_break = (
            low_pivot is not None
            and low_pivot["pivot_index"] not in consumed_pivots
            and candle["close"] < low_pivot["price"]
        )

        if not bullish_break and not bearish_break:
            continue

        if bullish_break and bearish_break:
            events.append(
                {
                    "event_type": "ambiguous_dual_structure_break",
                    "direction": "ambiguous",
                    "break_index": index,
                    "break_timestamp": candle["timestamp"],
                    "status": "ambiguous_same_candle_high_and_low_break",
                    "interpretation_status": "ohlc_derived_unverified",
                }
            )
            consumed_pivots.add(high_pivot["pivot_index"])
            consumed_pivots.add(low_pivot["pivot_index"])
            continue

        direction = "bullish" if bullish_break else "bearish"
        pivot = high_pivot if bullish_break else low_pivot
        event_type = "BOS" if trend is None or trend == direction else "CHoCH"
        events.append(
            {
                "event_type": event_type,
                "direction": direction,
                "break_index": index,
                "break_timestamp": candle["timestamp"],
                "broken_level": pivot["price"],
                "pivot_index": pivot["pivot_index"],
                "pivot_timestamp": pivot["pivot_timestamp"],
                "pivot_confirmation_index": pivot["confirmed_at_index"],
                "pivot_confirmation_timestamp": pivot["confirmation_timestamp"],
                "bars_after_pivot_confirmation": index - pivot["confirmed_at_index"],
                "break_basis": "candle_close",
                "status": "confirmed_close_break",
                "interpretation_status": "ohlc_derived_unverified",
            }
        )
        consumed_pivots.add(pivot["pivot_index"])
        trend = direction

    return events


def _detect_fair_value_gaps(
    candles: list[dict[str, Any]], min_gap_price: float
) -> list[dict[str, Any]]:
    """Detect three-candle fair-value gaps and track later price mitigation."""
    gaps: list[dict[str, Any]] = []
    for index in range(2, len(candles)):
        first = candles[index - 2]
        middle = candles[index - 1]
        current = candles[index]
        bullish_gap = current["low"] - first["high"]
        bearish_gap = first["low"] - current["high"]

        if bullish_gap > min_gap_price and middle["close"] > middle["open"]:
            direction = "bullish"
            lower = first["high"]
            upper = current["low"]
        elif bearish_gap > min_gap_price and middle["close"] < middle["open"]:
            direction = "bearish"
            lower = current["high"]
            upper = first["low"]
        else:
            continue

        touched = False
        mitigated = False
        first_touch_index = None
        mitigation_index = None
        for later_index in range(index + 1, len(candles)):
            later = candles[later_index]
            overlaps = later["low"] <= upper and later["high"] >= lower
            if overlaps and not touched:
                touched = True
                first_touch_index = later_index
            if direction == "bullish" and later["low"] <= lower:
                mitigated = True
                mitigation_index = later_index
                break
            if direction == "bearish" and later["high"] >= upper:
                mitigated = True
                mitigation_index = later_index
                break

        if mitigated:
            status = "fully_mitigated"
        elif touched:
            status = "partially_mitigated"
        else:
            status = "unmitigated"

        gaps.append(
            {
                "direction": direction,
                "formation_index": index,
                "formation_timestamp": current["timestamp"],
                "confirmation_index": index,
                "confirmation_timestamp": current["timestamp"],
                "lower_bound": lower,
                "upper_bound": upper,
                "gap_size": upper - lower,
                "status_as_of_last_candle": status,
                "first_touch_index": first_touch_index,
                "first_touch_timestamp": (
                    candles[first_touch_index]["timestamp"]
                    if first_touch_index is not None
                    else None
                ),
                "mitigation_index": mitigation_index,
                "mitigation_timestamp": (
                    candles[mitigation_index]["timestamp"]
                    if mitigation_index is not None
                    else None
                ),
                "interpretation_status": "ohlc_derived_unverified",
            }
        )
    return gaps



def _detect_order_blocks(
    candles: list[dict[str, Any]], structure_breaks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Derive last-opposing-candle order-block candidates from confirmed breaks."""
    blocks: list[dict[str, Any]] = []
    seen_origins: set[tuple[int, str]] = set()

    for event in structure_breaks:
        direction = event["direction"]
        if direction not in {"bullish", "bearish"}:
            continue
        start_index = event["pivot_index"] + 1
        end_index = event["break_index"]
        origin_index = None
        for index in range(end_index - 1, start_index - 1, -1):
            candle = candles[index]
            is_opposing = (
                candle["close"] < candle["open"]
                if direction == "bullish"
                else candle["close"] > candle["open"]
            )
            if is_opposing:
                origin_index = index
                break

        if origin_index is None or (origin_index, direction) in seen_origins:
            continue
        seen_origins.add((origin_index, direction))
        origin = candles[origin_index]
        lower = origin["low"]
        upper = origin["high"]
        first_touch_index = None
        mitigation_index = None
        invalidation_index = None

        for later_index in range(end_index + 1, len(candles)):
            later = candles[later_index]
            overlaps = later["low"] <= upper and later["high"] >= lower
            if overlaps and first_touch_index is None:
                first_touch_index = later_index

            invalidated = (
                later["close"] < lower
                if direction == "bullish"
                else later["close"] > upper
            )
            fully_traversed = (
                later["low"] <= lower
                if direction == "bullish"
                else later["high"] >= upper
            )
            if invalidated:
                invalidation_index = later_index
                break
            if fully_traversed:
                mitigation_index = later_index
                break

        if invalidation_index is not None:
            status = "invalidated"
        elif mitigation_index is not None:
            status = "fully_mitigated"
        elif first_touch_index is not None:
            status = "partially_mitigated"
        else:
            status = "unmitigated"

        blocks.append(
            {
                "direction": direction,
                "source_break_type": event["event_type"],
                "break_index": end_index,
                "break_timestamp": event["break_timestamp"],
                "origin_index": origin_index,
                "origin_timestamp": origin["timestamp"],
                "lower_bound": lower,
                "upper_bound": upper,
                "status_as_of_last_candle": status,
                "first_touch_index": first_touch_index,
                "first_touch_timestamp": (
                    candles[first_touch_index]["timestamp"]
                    if first_touch_index is not None
                    else None
                ),
                "mitigation_index": mitigation_index,
                "mitigation_timestamp": (
                    candles[mitigation_index]["timestamp"]
                    if mitigation_index is not None
                    else None
                ),
                "invalidation_index": invalidation_index,
                "invalidation_timestamp": (
                    candles[invalidation_index]["timestamp"]
                    if invalidation_index is not None
                    else None
                ),
                "interpretation_status": "ohlc_derived_unverified",
            }
        )

    return blocks


def analyze_market_structure(
    candles: list[dict[str, Any]],
    *,
    left_bars: int = 2,
    right_bars: int = 2,
    equal_tolerance_price: float = 0.0,
    min_fvg_gap_price: float = 0.0,
) -> dict[str, Any]:
    """Find confirmed fractal pivots and classify HH/HL/LH/LL without look-ahead leakage.

    A pivot at index i is only emitted after right_bars later candles are present.
    pivot_timestamp identifies where the extreme occurred; confirmation_timestamp
    identifies when the information became available.
    """
    if not isinstance(candles, list) or len(candles) < left_bars + right_bars + 1:
        raise ValueError("Not enough candles for the selected left_bars/right_bars.")
    if len(candles) > 10000:
        raise ValueError("At most 10000 candles can be analyzed per request.")
    if not 1 <= left_bars <= 100 or not 1 <= right_bars <= 100:
        raise ValueError("left_bars and right_bars must be between 1 and 100.")
    if not isfinite(equal_tolerance_price) or equal_tolerance_price < 0:
        raise ValueError("equal_tolerance_price must be a finite non-negative number.")
    if not isfinite(min_fvg_gap_price) or min_fvg_gap_price < 0:
        raise ValueError("min_fvg_gap_price must be a finite non-negative number.")

    normalized: list[dict[str, Any]] = []
    previous_timestamp: datetime | None = None
    for index, candle in enumerate(candles):
        timestamp = _parse_timestamp(candle.get("timestamp"), index)
        if previous_timestamp is not None and timestamp <= previous_timestamp:
            raise ValueError("Candle timestamps must be strictly increasing and unique.")
        previous_timestamp = timestamp
        values: dict[str, float] = {}
        for field in ("open", "high", "low", "close"):
            try:
                number = float(candle[field])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"candles[{index}].{field} must be numeric.") from exc
            if not isfinite(number):
                raise ValueError(f"candles[{index}].{field} must be finite.")
            values[field] = number
        if values["high"] < max(values["open"], values["close"], values["low"]):
            raise ValueError(f"candles[{index}].high is inconsistent with OHLC values.")
        if values["low"] > min(values["open"], values["close"], values["high"]):
            raise ValueError(f"candles[{index}].low is inconsistent with OHLC values.")
        normalized.append({"timestamp": candle["timestamp"], **values})

    pivots: list[dict[str, Any]] = []
    last_by_type: dict[str, dict[str, Any]] = {}
    for index in range(left_bars, len(normalized) - right_bars):
        left = normalized[index - left_bars : index]
        right = normalized[index + 1 : index + right_bars + 1]
        candle = normalized[index]
        is_high = candle["high"] >= max(item["high"] for item in left) and candle["high"] > max(
            item["high"] for item in right
        )
        is_low = candle["low"] <= min(item["low"] for item in left) and candle["low"] < min(
            item["low"] for item in right
        )

        for pivot_type, qualifies, price_field in (
            ("high", is_high, "high"),
            ("low", is_low, "low"),
        ):
            if not qualifies:
                continue
            price = candle[price_field]
            previous = last_by_type.get(pivot_type)
            label = f"initial_{pivot_type}"
            if previous is not None:
                delta = price - previous["price"]
                if abs(delta) <= equal_tolerance_price:
                    label = "EH" if pivot_type == "high" else "EL"
                elif pivot_type == "high":
                    label = "HH" if delta > 0 else "LH"
                else:
                    label = "HL" if delta > 0 else "LL"
            pivot = {
                "pivot_type": pivot_type,
                "label": label,
                "pivot_index": index,
                "pivot_timestamp": candle["timestamp"],
                "price": price,
                "confirmed": True,
                "confirmed_at_index": index + right_bars,
                "confirmation_timestamp": normalized[index + right_bars]["timestamp"],
                "confirmation_delay_bars": right_bars,
            }
            # Keep the more extreme of consecutive same-side pivots. This avoids
            # emitting several adjacent highs/lows in a choppy plateau.
            if previous is not None and previous["pivot_index"] == index - 1:
                more_extreme = (
                    price > previous["price"] if pivot_type == "high" else price < previous["price"]
                )
                if not more_extreme:
                    continue
                pivots.remove(previous)
            pivots.append(pivot)
            last_by_type[pivot_type] = pivot

    pivots.sort(key=lambda item: (item["pivot_index"], item["pivot_type"]))
    high_labels = [item["label"] for item in pivots if item["pivot_type"] == "high"]
    low_labels = [item["label"] for item in pivots if item["pivot_type"] == "low"]
    high_structure_labels = {"HH", "LH", "EH"}
    low_structure_labels = {"HL", "LL", "EL"}
    last_high = next(
        (label for label in reversed(high_labels) if label in high_structure_labels), None
    )
    last_low = next(
        (label for label in reversed(low_labels) if label in low_structure_labels), None
    )
    if last_high == "HH" and last_low == "HL":
        bias = "bullish_structure"
    elif last_high == "LH" and last_low == "LL":
        bias = "bearish_structure"
    else:
        bias = "mixed_or_insufficient_structure"

    structure_breaks = _detect_structure_breaks(normalized, pivots)
    fair_value_gaps = _detect_fair_value_gaps(normalized, min_fvg_gap_price)
    order_blocks = _detect_order_blocks(normalized, structure_breaks)

    return {
        "detector": "confirmed_fractal_market_structure_v2",
        "structure_breaks": structure_breaks,
        "fair_value_gaps": fair_value_gaps,
        "order_blocks": order_blocks,
        "candle_count": len(normalized),
        "parameters": {
            "left_bars": left_bars,
            "right_bars": right_bars,
            "equal_tolerance_price": equal_tolerance_price,
            "min_fvg_gap_price": min_fvg_gap_price,
        },
        "pivots": pivots,
        "summary": {
            "swing_highs": sum(item["pivot_type"] == "high" for item in pivots),
            "swing_lows": sum(item["pivot_type"] == "low" for item in pivots),
            "HH": sum(item["label"] == "HH" for item in pivots),
            "HL": sum(item["label"] == "HL" for item in pivots),
            "LH": sum(item["label"] == "LH" for item in pivots),
            "LL": sum(item["label"] == "LL" for item in pivots),
            "equal_highs": sum(item["label"] == "EH" for item in pivots),
            "equal_lows": sum(item["label"] == "EL" for item in pivots),
            "structure_bias": bias,
            "BOS": sum(item["event_type"] == "BOS" for item in structure_breaks),
            "CHoCH": sum(item["event_type"] == "CHoCH" for item in structure_breaks),
            "structure_break_count": len(structure_breaks),
            "fair_value_gap_count": len(fair_value_gaps),
            "bullish_fvg_count": sum(item["direction"] == "bullish" for item in fair_value_gaps),
            "bearish_fvg_count": sum(
                item["direction"] == "bearish" for item in fair_value_gaps
            ),
            "order_block_count": len(order_blocks),
            "bullish_order_block_count": sum(
                item["direction"] == "bullish" for item in order_blocks
            ),
            "bearish_order_block_count": sum(
                item["direction"] == "bearish" for item in order_blocks
            ),
        },
        "as_of_timestamp": normalized[-1]["timestamp"],
        "interpretation_status": "ohlc_derived_confirmed_pivots",
        "limitations": [
            "A pivot is only known after the configured right_bars have closed.",
            "The caller must supply closed, correctly ordered candles from one symbol/timeframe.",
            "BOS/CHoCH uses candle closes and only pivots confirmed at or before the break candle.",
            (
                "A same-candle break above the active swing high and below "
                "the active swing low is ambiguous."
            ),
            (
                "Structure events are analytical observations, not trading signals "
                "or execution instructions."
            ),
            (
                "FVG mitigation status is evaluated using later supplied candles and "
                "must not be treated as known at formation time."
            ),
            (
                "Order blocks are last-opposing-candle candidates before a confirmed "
                "structure break; mitigation and invalidation use later supplied candles."
            ),
        ],
    }
