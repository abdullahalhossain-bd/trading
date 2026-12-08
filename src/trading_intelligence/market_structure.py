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


def analyze_market_structure(
    candles: list[dict[str, Any]],
    *,
    left_bars: int = 2,
    right_bars: int = 2,
    equal_tolerance_price: float = 0.0,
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
        is_high = candle["high"] >= max(item["high"] for item in left) and candle[
            "high"
        ] > max(item["high"] for item in right)
        is_low = candle["low"] <= min(item["low"] for item in left) and candle[
            "low"
        ] < min(item["low"] for item in right)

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
                    price > previous["price"]
                    if pivot_type == "high"
                    else price < previous["price"]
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

    return {
        "detector": "confirmed_fractal_market_structure_v1",
        "candle_count": len(normalized),
        "parameters": {
            "left_bars": left_bars,
            "right_bars": right_bars,
            "equal_tolerance_price": equal_tolerance_price,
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
        },
        "as_of_timestamp": normalized[-1]["timestamp"],
        "interpretation_status": "ohlc_derived_confirmed_pivots",
        "limitations": [
            "A pivot is only known after the configured right_bars have closed.",
            "The caller must supply closed, correctly ordered candles from one symbol/timeframe.",
            "This endpoint does not infer chart pixels, BOS/CHoCH, or trading signals.",
        ],
    }
