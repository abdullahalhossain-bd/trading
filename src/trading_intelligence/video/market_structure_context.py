"""Causal SMC/ICT market-structure context from broker OHLC candles."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from trading_intelligence.market_structure import analyze_market_structure


def analyze_frame_market_structure(
    candles: list[dict[str, Any]],
    *,
    frame_time_utc: str,
    timeframe_seconds: int,
    dealing_range: dict[str, Any] | None = None,
    fibonacci_anchors: dict[str, Any] | None = None,
    lookback_bars: int = 200,
    market_time_exact: bool = False,
) -> dict[str, Any]:
    """Analyze only candles fully closed at the frame time, at internal/external scales."""
    if type(timeframe_seconds) is not int or timeframe_seconds <= 0:
        raise ValueError("timeframe_seconds must be a positive integer.")
    if type(lookback_bars) is not int or not 20 <= lookback_bars <= 2000:
        raise ValueError("lookback_bars must be between 20 and 2000.")
    try:
        as_of = datetime.fromisoformat(frame_time_utc.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as exc:
        raise ValueError("frame_time_utc must be ISO-8601.") from exc
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("frame_time_utc must include a timezone.")
    as_of = as_of.astimezone(timezone.utc)

    closed: list[dict[str, Any]] = []
    excluded_unclosed = 0
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            continue
        raw_time = candle.get("open_time", candle.get("timestamp"))
        try:
            opened = datetime.fromisoformat(str(raw_time).replace("Z", "+00:00"))
        except ValueError:
            continue
        if opened.tzinfo is None or opened.utcoffset() is None:
            continue
        opened = opened.astimezone(timezone.utc)
        if opened + timedelta(seconds=timeframe_seconds) > as_of:
            excluded_unclosed += 1
            continue
        closed.append(
            {
                "timestamp": opened.isoformat(),
                "open": candle.get("open"),
                "high": candle.get("high"),
                "low": candle.get("low"),
                "close": candle.get("close"),
            }
        )
    closed.sort(key=lambda item: item["timestamp"])
    if len(closed) > lookback_bars:
        closed = closed[-lookback_bars:]

    if len(closed) < 7:
        return {
            "status": "insufficient_closed_candle_history",
            "as_of_timestamp": as_of.isoformat(),
            "closed_candle_count": len(closed),
            "excluded_unclosed_count": excluded_unclosed,
            "market_time_exact": market_time_exact,
            "required_minimum": 7,
            "interpretation_status": "research_only",
        }

    internal = analyze_market_structure(closed, left_bars=1, right_bars=1)
    external = analyze_market_structure(closed, left_bars=3, right_bars=3)
    external_break_keys = {
        (item.get("break_index"), item.get("direction"), item.get("event_type"))
        for item in external["structure_breaks"]
    }
    internal_bos = [
        item
        for item in internal["structure_breaks"]
        if item.get("event_type") == "BOS"
        and (
            item.get("break_index"),
            item.get("direction"),
            item.get("event_type"),
        )
        not in external_break_keys
    ]
    mss_candidates = [
        {
            **sequence,
            "concept": "MSS_candidate",
            "basis": "opposing_side_sweep_then_displacement_then_CHoCH",
        }
        for sequence in external["inducement_sequences"]
        if sequence.get("structure_event_type") == "CHoCH"
    ]

    range_context: dict[str, Any] = {
        "status": "not_calculated",
        "reason": "explicit_dealing_range_required",
    }
    if isinstance(dealing_range, dict):
        try:
            range_high = float(dealing_range["high"])
            range_low = float(dealing_range["low"])
            last_price = float(closed[-1]["close"])
        except (KeyError, TypeError, ValueError):
            range_context = {"status": "invalid_explicit_dealing_range"}
        else:
            if range_high <= range_low or not range_low <= last_price <= range_high:
                range_context = {"status": "invalid_or_noncontaining_dealing_range"}
            else:
                equilibrium = (range_high + range_low) / 2
                range_context = {
                    "status": "calculated_from_explicit_range",
                    "high": range_high,
                    "low": range_low,
                    "equilibrium_50_percent": equilibrium,
                    "last_closed_price": last_price,
                    "location": (
                        "premium"
                        if last_price > equilibrium
                        else "discount"
                        if last_price < equilibrium
                        else "equilibrium"
                    ),
                    "source": dealing_range.get("source", "video_market_metadata"),
                }

    fibonacci_context: dict[str, Any] = {
        "status": "not_calculated",
        "reason": "two_explicit_swing_anchors_required",
    }
    if isinstance(fibonacci_anchors, dict):
        try:
            anchor_a = float(fibonacci_anchors["anchor_a_price"])
            anchor_b = float(fibonacci_anchors["anchor_b_price"])
            ratios = fibonacci_anchors.get("ratios", [0.0, 0.5, 0.618, 0.705, 0.786, 1.0])
            ratio_values = [float(value) for value in ratios]
        except (KeyError, TypeError, ValueError):
            fibonacci_context = {"status": "invalid_explicit_fibonacci_anchors"}
        else:
            if (
                not ratio_values
                or not all(
                    value == value and abs(value) != float("inf") and 0 <= value <= 1
                    for value in ratio_values
                )
                or anchor_a == anchor_b
                or not all(
                    value == value and abs(value) != float("inf")
                    for value in (anchor_a, anchor_b)
                )
            ):
                fibonacci_context = {"status": "invalid_explicit_fibonacci_anchors"}
            else:
                fibonacci_context = {
                    "status": "calculated_from_explicit_anchors",
                    "anchor_a_price": anchor_a,
                    "anchor_b_price": anchor_b,
                    "direction_convention": fibonacci_anchors.get(
                        "direction_convention", "anchor_a_to_anchor_b"
                    ),
                    "levels": [
                        {
                            "ratio": ratio,
                            "price": anchor_a + (anchor_b - anchor_a) * ratio,
                        }
                        for ratio in ratio_values
                    ],
                    "source": fibonacci_anchors.get("source", "video_market_metadata"),
                    "requires_visual_review": True,
                }

    return {
        "status": "analyzed",
        "as_of_timestamp": as_of.isoformat(),
        "market_time_exact": market_time_exact,
        "last_closed_candle_timestamp": closed[-1]["timestamp"],
        "closed_candle_count": len(closed),
        "excluded_unclosed_count": excluded_unclosed,
        "internal_structure": {
            "scale": "1_left_1_right_confirmed_pivots",
            "structure_breaks": internal["structure_breaks"],
            "pivots": internal["pivots"],
            "internal_BOS_candidates": internal_bos,
            "liquidity_sweeps": internal["liquidity_sweeps"],
            "fair_value_gaps": internal["fair_value_gaps"],
            "order_blocks": internal["order_blocks"],
            "displacement_candles": internal["displacement_candles"],
        },
        "external_structure": {
            "scale": "3_left_3_right_confirmed_pivots",
            "structure_bias": external["summary"]["structure_bias"],
            "structure_breaks": external["structure_breaks"],
            "pivots": external["pivots"],
            "liquidity_pools": external["liquidity_pools"],
            "liquidity_sweeps": external["liquidity_sweeps"],
            "fair_value_gaps": external["fair_value_gaps"],
            "order_blocks": external["order_blocks"],
            "displacement_candles": external["displacement_candles"],
            "inducement_sequences": external["inducement_sequences"],
            "MSS_candidates": mss_candidates,
        },
        "premium_discount": range_context,
        "fibonacci": fibonacci_context,
        "knowledge_references": [
            "BOS",
            "I_BOS",
            "CHoCH",
            "MSS",
            "LIQUIDITY_SWEEP",
            "FVG",
            "ORDER_BLOCK",
            "DISPLACEMENT",
            "INDUCEMENT",
            "PREMIUM_DISCOUNT",
        ],
        "interpretation_status": "ohlc_derived_research_candidates",
        "safety": {
            "only_fully_closed_candles_used": True,
            "future_candles_used": False,
            "market_data_is_ground_truth_for_chart_price_axis": False,
            "trading_signal_created": False,
            "execution_authorized": False,
        },
        "limitations": [
            (
                "Internal and external swing scales are configurable heuristics, "
                "not universal ICT definitions."
            ),
            "MSS is reported only as a candidate sweep-displacement-CHoCH sequence.",
            (
                "Premium/discount requires explicit dealing-range anchors; arbitrary "
                "lookback extremes are not assumed."
            ),
            "Fibonacci requires explicit chart anchors and is not inferred from OHLC alone.",
            "Broker-feed differences, spread and candle construction can change structure results.",
        ],
    }
