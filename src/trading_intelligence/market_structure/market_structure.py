from __future__ import annotations

from datetime import UTC, datetime
from math import isfinite
from typing import Any

from trading_intelligence.breaker_mitigation_blocks import (
    OrderBlockInput,
    detect_breaker_and_mitigation_blocks,
)
from trading_intelligence.ifvg_and_bpr import (
    FVGZone,
    detect_balanced_price_ranges,
    detect_inversion_fvgs,
)
from trading_intelligence.time_based_liquidity import detect_time_based_liquidity


def _mean(values: list[float]) -> float:
    """Calculate a mean without overflowing when finite values share a large offset."""
    mean = values[0]
    for count, value in enumerate(values[1:], start=2):
        mean += (value - mean) / count
    return mean


def _parse_timestamp(value: Any, index: int) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"candles[{index}].timestamp must be a non-empty ISO-8601 string.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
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
    consumed_pivots: set[tuple[str, int]] = set()
    trend: str | None = None
    events: list[dict[str, Any]] = []

    for index, candle in enumerate(candles):
        for pivot in pivots_by_confirmation.get(index, []):
            active_levels[pivot["pivot_type"]] = pivot

        high_pivot = active_levels["high"]
        low_pivot = active_levels["low"]
        bullish_break = (
            high_pivot is not None
            and ("high", high_pivot["pivot_index"]) not in consumed_pivots
            and candle["close"] > high_pivot["price"]
        )
        bearish_break = (
            low_pivot is not None
            and ("low", low_pivot["pivot_index"]) not in consumed_pivots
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
            consumed_pivots.add(("high", high_pivot["pivot_index"]))
            consumed_pivots.add(("low", low_pivot["pivot_index"]))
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
        consumed_pivots.add((pivot["pivot_type"], pivot["pivot_index"]))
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
                    candles[mitigation_index]["timestamp"] if mitigation_index is not None else None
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
                later["close"] < lower if direction == "bullish" else later["close"] > upper
            )
            fully_traversed = (
                later["low"] <= lower if direction == "bullish" else later["high"] >= upper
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
                    candles[mitigation_index]["timestamp"] if mitigation_index is not None else None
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


def _detect_liquidity_pools_and_sweeps(
    candles: list[dict[str, Any]],
    pivots: list[dict[str, Any]],
    *,
    equal_tolerance_price: float,
    sweep_buffer_price: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group confirmed equal pivots and detect later wick-through/rejection sweeps."""
    pools: list[dict[str, Any]] = []
    sweeps: list[dict[str, Any]] = []

    for pivot_type in ("high", "low"):
        same_side = sorted(
            (pivot for pivot in pivots if pivot["pivot_type"] == pivot_type),
            key=lambda item: item["pivot_index"],
        )
        clusters: list[list[dict[str, Any]]] = []
        for pivot in same_side:
            if not clusters:
                clusters.append([pivot])
                continue
            cluster = clusters[-1]
            mean_price = _mean([item["price"] for item in cluster])
            if abs(pivot["price"] - mean_price) <= equal_tolerance_price:
                cluster.append(pivot)
            else:
                clusters.append([pivot])

        for cluster in clusters:
            if len(cluster) < 2:
                continue
            level = _mean([item["price"] for item in cluster])
            confirmation_index = max(item["confirmed_at_index"] for item in cluster)
            pool_index = len(pools)
            pool_id = f"{'buy_side' if pivot_type == 'high' else 'sell_side'}_{pool_index + 1}"
            pool_sweeps: list[dict[str, Any]] = []
            for index in range(confirmation_index + 1, len(candles)):
                candle = candles[index]
                if pivot_type == "high":
                    swept = candle["high"] > level + sweep_buffer_price and candle["close"] < level
                    direction = "buy_side"
                else:
                    swept = candle["low"] < level - sweep_buffer_price and candle["close"] > level
                    direction = "sell_side"
                if not swept:
                    continue
                sweep = {
                    "pool_id": pool_id,
                    "liquidity_side": direction,
                    "sweep_index": index,
                    "sweep_timestamp": candle["timestamp"],
                    "pool_level": level,
                    "wick_extreme": candle["high"] if pivot_type == "high" else candle["low"],
                    "rejection_close": candle["close"],
                    "status": "wick_through_rejection_close",
                    "interpretation_status": "ohlc_derived_unverified",
                }
                pool_sweeps.append(sweep)
                sweeps.append(sweep)

            pools.append(
                {
                    "pool_id": pool_id,
                    "liquidity_side": "buy_side" if pivot_type == "high" else "sell_side",
                    "pivot_type": pivot_type,
                    "level": level,
                    "tolerance_price": equal_tolerance_price,
                    "pivot_count": len(cluster),
                    "pivot_indices": [item["pivot_index"] for item in cluster],
                    "pivot_timestamps": [item["pivot_timestamp"] for item in cluster],
                    "confirmation_index": confirmation_index,
                    "confirmation_timestamp": candles[confirmation_index]["timestamp"],
                    "status_as_of_last_candle": "swept" if pool_sweeps else "unswept",
                    "sweep_count": len(pool_sweeps),
                    "first_sweep_index": pool_sweeps[0]["sweep_index"] if pool_sweeps else None,
                    "first_sweep_timestamp": (
                        pool_sweeps[0]["sweep_timestamp"] if pool_sweeps else None
                    ),
                    "interpretation_status": "ohlc_derived_unverified",
                }
            )

    return pools, sweeps


def _detect_displacement_candles(
    candles: list[dict[str, Any]],
    *,
    atr_period: int,
    atr_multiplier: float,
    min_body_ratio: float,
    close_location_threshold: float,
) -> list[dict[str, Any]]:
    """Find large directional candles relative to prior-only ATR."""
    true_ranges: list[float] = []
    previous_close: float | None = None
    for candle in candles:
        true_range = candle["high"] - candle["low"]
        if previous_close is not None:
            true_range = max(
                true_range,
                abs(candle["high"] - previous_close),
                abs(candle["low"] - previous_close),
            )
        true_ranges.append(true_range)
        previous_close = candle["close"]

    events: list[dict[str, Any]] = []
    for index, candle in enumerate(candles):
        if index < atr_period:
            continue
        atr = _mean(true_ranges[index - atr_period : index])
        candle_range = candle["high"] - candle["low"]
        if atr <= 0 or candle_range <= 0:
            continue
        range_atr_multiple = candle_range / atr
        if not isfinite(range_atr_multiple):
            raise ValueError(f"displacement range/ATR multiple is not finite at candles[{index}].")
        if range_atr_multiple < atr_multiplier:
            continue
        body_ratio = abs(candle["close"] - candle["open"]) / candle_range
        if body_ratio < min_body_ratio:
            continue
        if candle["close"] > candle["open"]:
            direction = "bullish"
            close_location = (candle["close"] - candle["low"]) / candle_range
            qualifies = close_location >= close_location_threshold
        elif candle["close"] < candle["open"]:
            direction = "bearish"
            close_location = (candle["high"] - candle["close"]) / candle_range
            qualifies = close_location >= close_location_threshold
        else:
            continue
        if not qualifies:
            continue
        events.append(
            {
                "direction": direction,
                "index": index,
                "timestamp": candle["timestamp"],
                "open": candle["open"],
                "high": candle["high"],
                "low": candle["low"],
                "close": candle["close"],
                "true_range": candle_range,
                "atr": atr,
                "range_atr_multiple": range_atr_multiple,
                "body_ratio": body_ratio,
                "close_location_strength": close_location,
                "status": "ohlc_displacement_candidate",
                "interpretation_status": "ohlc_derived_unverified",
            }
        )
    return events


def _detect_inducement_sequences(
    liquidity_sweeps: list[dict[str, Any]],
    structure_breaks: list[dict[str, Any]],
    displacement_candles: list[dict[str, Any]],
    *,
    max_bars: int,
) -> list[dict[str, Any]]:
    """Link an opposing-side liquidity rejection to later displacement and structure break."""
    sequences: list[dict[str, Any]] = []
    for sweep in liquidity_sweeps:
        expected_direction = "bearish" if sweep["liquidity_side"] == "buy_side" else "bullish"
        for event in structure_breaks:
            if event["direction"] != expected_direction:
                continue
            sweep_index = sweep["sweep_index"]
            break_index = event["break_index"]
            if not sweep_index < break_index <= sweep_index + max_bars:
                continue
            matching_displacement = next(
                (
                    item
                    for item in displacement_candles
                    if item["direction"] == expected_direction
                    and sweep_index < item["index"] <= break_index
                ),
                None,
            )
            if matching_displacement is None:
                continue
            sequences.append(
                {
                    "sequence_type": "sweep_displacement_structure_break",
                    "inducement_side": sweep["liquidity_side"],
                    "direction": expected_direction,
                    "sweep_pool_id": sweep["pool_id"],
                    "sweep_index": sweep_index,
                    "sweep_timestamp": sweep["sweep_timestamp"],
                    "displacement_index": matching_displacement["index"],
                    "displacement_timestamp": matching_displacement["timestamp"],
                    "structure_event_type": event["event_type"],
                    "structure_break_index": break_index,
                    "structure_break_timestamp": event["break_timestamp"],
                    "bars_from_sweep_to_break": break_index - sweep_index,
                    "status": "candidate_sequence",
                    "interpretation_status": "ohlc_derived_unverified",
                }
            )
    return sequences


def analyze_market_structure(
    candles: list[dict[str, Any]],
    *,
    left_bars: int = 2,
    right_bars: int = 2,
    equal_tolerance_price: float = 0.0,
    min_fvg_gap_price: float = 0.0,
    liquidity_sweep_buffer_price: float = 0.0,
    displacement_atr_period: int = 14,
    displacement_atr_multiplier: float = 1.5,
    displacement_min_body_ratio: float = 0.65,
    displacement_close_location_threshold: float = 0.75,
    inducement_max_bars: int = 20,
) -> dict[str, Any]:
    """Find confirmed fractal pivots and classify HH/HL/LH/LL without look-ahead leakage.

    A pivot at index i is only emitted after right_bars later candles are present.
    pivot_timestamp identifies where the extreme occurred; confirmation_timestamp
    identifies when the information became available.
    """
    if not isinstance(candles, list):
        raise ValueError("candles must be a list.")
    for name, value in (
        ("left_bars", left_bars),
        ("right_bars", right_bars),
        ("displacement_atr_period", displacement_atr_period),
        ("inducement_max_bars", inducement_max_bars),
    ):
        if type(value) is not int:
            raise ValueError(f"{name} must be an integer.")
    for name, value in (
        ("equal_tolerance_price", equal_tolerance_price),
        ("min_fvg_gap_price", min_fvg_gap_price),
        ("liquidity_sweep_buffer_price", liquidity_sweep_buffer_price),
        ("displacement_atr_multiplier", displacement_atr_multiplier),
        ("displacement_min_body_ratio", displacement_min_body_ratio),
        ("displacement_close_location_threshold", displacement_close_location_threshold),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number.")
        try:
            finite = isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"{name} must be a finite number.")
    if len(candles) < left_bars + right_bars + 1:
        raise ValueError("Not enough candles for the selected left_bars/right_bars.")
    if len(candles) > 10000:
        raise ValueError("At most 10000 candles can be analyzed per request.")
    if not 1 <= left_bars <= 100 or not 1 <= right_bars <= 100:
        raise ValueError("left_bars and right_bars must be between 1 and 100.")
    if equal_tolerance_price < 0:
        raise ValueError("equal_tolerance_price must be a finite non-negative number.")
    if min_fvg_gap_price < 0:
        raise ValueError("min_fvg_gap_price must be a finite non-negative number.")
    if liquidity_sweep_buffer_price < 0:
        raise ValueError("liquidity_sweep_buffer_price must be a finite non-negative number.")
    if not 1 <= displacement_atr_period <= 200:
        raise ValueError("displacement_atr_period must be between 1 and 200.")
    if displacement_atr_multiplier <= 0:
        raise ValueError("displacement_atr_multiplier must be a finite positive number.")
    if not 0 < displacement_min_body_ratio <= 1:
        raise ValueError("displacement_min_body_ratio must be between 0 and 1.")
    if not 0.5 <= displacement_close_location_threshold <= 1:
        raise ValueError("displacement_close_location_threshold must be between 0.5 and 1.")
    if not 1 <= inducement_max_bars <= 500:
        raise ValueError("inducement_max_bars must be between 1 and 500.")

    normalized: list[dict[str, Any]] = []
    previous_timestamp: datetime | None = None
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise ValueError(f"candles[{index}] must be an object.")
        timestamp = _parse_timestamp(candle.get("timestamp"), index)
        if previous_timestamp is not None and timestamp <= previous_timestamp:
            raise ValueError("Candle timestamps must be strictly increasing and unique.")
        previous_timestamp = timestamp
        values: dict[str, float] = {}
        for field in ("open", "high", "low", "close"):
            try:
                raw_value = candle[field]
                if isinstance(raw_value, bool):
                    raise TypeError
                number = float(raw_value)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"candles[{index}].{field} must be numeric.") from exc
            if not isfinite(number):
                raise ValueError(f"candles[{index}].{field} must be finite.")
            values[field] = number
        if values["high"] < max(values["open"], values["close"], values["low"]):
            raise ValueError(f"candles[{index}].high is inconsistent with OHLC values.")
        if values["low"] > min(values["open"], values["close"], values["high"]):
            raise ValueError(f"candles[{index}].low is inconsistent with OHLC values.")
        normalized.append({"timestamp": candle["timestamp"], **values})

    price_span = max(candle["high"] for candle in normalized) - min(
        candle["low"] for candle in normalized
    )
    if not isfinite(price_span):
        raise ValueError("Candle price range across the dataset must be finite.")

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
    time_based_liquidity = detect_time_based_liquidity(normalized)
    fair_value_gaps = _detect_fair_value_gaps(normalized, min_fvg_gap_price)

    fvg_zones = [
        FVGZone(
            index=gap["formation_index"],
            kind="BULLISH_FVG" if gap["direction"] == "bullish" else "BEARISH_FVG",
            gap_low=gap["lower_bound"],
            gap_high=gap["upper_bound"],
        )
        for gap in fair_value_gaps
    ]
    inversion_fvgs = detect_inversion_fvgs(normalized, fvg_zones)
    balanced_price_ranges = detect_balanced_price_ranges(fvg_zones)
    inversion_fvg_events = [
        {
            "fvg_index": event.fvg_index,
            "inversion_index": event.inversion_index,
            "flipped_polarity": event.flipped_polarity,
            "zone_low": event.zone_low,
            "zone_high": event.zone_high,
            "retested": event.retested,
            "retest_index": event.retest_index,
            "interpretation_status": "ohlc_derived_unverified",
        }
        for event in inversion_fvgs
    ]
    bpr_events = [
        {
            "bullish_fvg_index": event.bullish_fvg_index,
            "bearish_fvg_index": event.bearish_fvg_index,
            "overlap_low": event.overlap_low,
            "overlap_high": event.overlap_high,
            "dominant_bias": event.dominant_bias,
            "interpretation_status": "ohlc_derived_unverified",
        }
        for event in balanced_price_ranges
    ]
    order_blocks = _detect_order_blocks(normalized, structure_breaks)
    liquidity_pools, liquidity_sweeps = _detect_liquidity_pools_and_sweeps(
        normalized,
        pivots,
        equal_tolerance_price=equal_tolerance_price,
        sweep_buffer_price=liquidity_sweep_buffer_price,
    )
    displacement_candles = _detect_displacement_candles(
        normalized,
        atr_period=displacement_atr_period,
        atr_multiplier=displacement_atr_multiplier,
        min_body_ratio=displacement_min_body_ratio,
        close_location_threshold=displacement_close_location_threshold,
    )
    inducement_sequences = _detect_inducement_sequences(
        liquidity_sweeps,
        structure_breaks,
        displacement_candles,
        max_bars=inducement_max_bars,
    )

    breaker_inputs = []
    for block in order_blocks:
        expected_sweep_side = "sell_side" if block["direction"] == "bullish" else "buy_side"
        had_prior_sweep = any(
            sweep["liquidity_side"] == expected_sweep_side
            and sweep["sweep_index"] < block["origin_index"]
            for sweep in liquidity_sweeps
        )
        breaker_inputs.append(
            OrderBlockInput(
                ob_index=block["origin_index"],
                kind="BULLISH_OB" if block["direction"] == "bullish" else "BEARISH_OB",
                zone_low=block["lower_bound"],
                zone_high=block["upper_bound"],
                had_liquidity_sweep=had_prior_sweep,
            )
        )
    flipped_blocks = detect_breaker_and_mitigation_blocks(normalized, breaker_inputs)
    breaker_blocks = [
        {
            "block_type": event.block_type,
            "polarity": event.polarity,
            "ob_index": event.ob_index,
            "break_index": event.break_index,
            "zone_low": event.zone_low,
            "zone_high": event.zone_high,
            "had_liquidity_sweep": event.had_liquidity_sweep,
            "retested": event.retested,
            "retest_index": event.retest_index,
            "interpretation_status": "ohlc_derived_unverified",
        }
        for event in flipped_blocks
    ]

    return {
        "detector": "confirmed_fractal_market_structure_v3",
        "structure_breaks": structure_breaks,
        "fair_value_gaps": fair_value_gaps,
        "inversion_fvgs": inversion_fvg_events,
        "balanced_price_ranges": bpr_events,
        "order_blocks": order_blocks,
        "breaker_mitigation_blocks": breaker_blocks,
        "liquidity_pools": liquidity_pools,
        "liquidity_sweeps": liquidity_sweeps,
        "time_based_liquidity": time_based_liquidity,
        "displacement_candles": displacement_candles,
        "inducement_sequences": inducement_sequences,
        "candle_count": len(normalized),
        "parameters": {
            "left_bars": left_bars,
            "right_bars": right_bars,
            "equal_tolerance_price": equal_tolerance_price,
            "min_fvg_gap_price": min_fvg_gap_price,
            "liquidity_sweep_buffer_price": liquidity_sweep_buffer_price,
            "displacement_atr_period": displacement_atr_period,
            "displacement_atr_multiplier": displacement_atr_multiplier,
            "displacement_min_body_ratio": displacement_min_body_ratio,
            "displacement_close_location_threshold": displacement_close_location_threshold,
            "inducement_max_bars": inducement_max_bars,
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
            "inversion_fvg_count": len(inversion_fvg_events),
            "bearish_ifvg_count": sum(
                item["flipped_polarity"] == "BEARISH_IFVG" for item in inversion_fvg_events
            ),
            "bullish_ifvg_count": sum(
                item["flipped_polarity"] == "BULLISH_IFVG" for item in inversion_fvg_events
            ),
            "balanced_price_range_count": len(bpr_events),
            "bullish_fvg_count": sum(item["direction"] == "bullish" for item in fair_value_gaps),
            "bearish_fvg_count": sum(item["direction"] == "bearish" for item in fair_value_gaps),
            "order_block_count": len(order_blocks),
            "breaker_block_count": sum(
                item["block_type"] == "BREAKER_BLOCK" for item in breaker_blocks
            ),
            "mitigation_block_count": sum(
                item["block_type"] == "MITIGATION_BLOCK" for item in breaker_blocks
            ),
            "flipped_block_retest_count": sum(item["retested"] for item in breaker_blocks),
            "bullish_order_block_count": sum(
                item["direction"] == "bullish" for item in order_blocks
            ),
            "bearish_order_block_count": sum(
                item["direction"] == "bearish" for item in order_blocks
            ),
            "liquidity_pool_count": len(liquidity_pools),
            "buy_side_liquidity_pool_count": sum(
                item["liquidity_side"] == "buy_side" for item in liquidity_pools
            ),
            "sell_side_liquidity_pool_count": sum(
                item["liquidity_side"] == "sell_side" for item in liquidity_pools
            ),
            "liquidity_sweep_count": len(liquidity_sweeps),
            "time_based_liquidity_pool_count": len(time_based_liquidity["pools"]),
            "time_based_liquidity_sweep_count": sum(
                pool["swept"] for pool in time_based_liquidity["pools"]
            ),
            "displacement_candle_count": len(displacement_candles),
            "bullish_displacement_count": sum(
                item["direction"] == "bullish" for item in displacement_candles
            ),
            "bearish_displacement_count": sum(
                item["direction"] == "bearish" for item in displacement_candles
            ),
            "inducement_sequence_count": len(inducement_sequences),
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
                "Time-based liquidity sessions use America/New_York wall-clock time; "
                "naive timestamps are interpreted as UTC, and sweep labels are OHLC-derived."
            ),
            (
                "FVG mitigation status is evaluated using later supplied candles and "
                "must not be treated as known at formation time."
            ),
            (
                "Order blocks are last-opposing-candle candidates before a confirmed "
                "structure break; mitigation and invalidation use later supplied candles."
            ),
            (
                "Liquidity pools require at least two confirmed same-side pivots within "
                "equal_tolerance_price; sweeps require a wick beyond the pool and a close "
                "back across it, strictly after all pool pivots are confirmed."
            ),
            "Liquidity sweeps are OHLC observations, not proof of stop orders or reversals.",
            (
                "Breaker/mitigation classification requires a qualifying detected sweep before "
                "the OB origin; it is an OHLC-derived candidate, not proof "
                "of institutional order flow."
            ),
            (
                "Displacement is a candle-range/body heuristic measured against prior-only ATR; "
                "it is not order-flow evidence."
            ),
            (
                "Inducement is a candidate sequence linking a liquidity sweep, same-direction "
                "displacement and a later opposite-direction structure break; it does not prove "
                "intent or trap behavior."
            ),
        ],
    }
