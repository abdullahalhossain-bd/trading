from __future__ import annotations

from typing import Any, Literal


Trend = Literal["BULLISH", "BEARISH", "NEUTRAL"]
Tier = Literal["MAJOR_MSS", "MINOR_MSS"]


def _find_confirmed_pivots(
    candles: list[dict[str, Any]], left: int, right: int
) -> list[dict[str, Any]]:
    """Find unique-window pivots; each becomes available only after right bars."""
    pivots: list[dict[str, Any]] = []
    for index in range(left, len(candles) - right):
        window = candles[index - left : index + right + 1]
        high = candles[index]["high"]
        low = candles[index]["low"]
        if sum(item["high"] == high for item in window) == 1:
            pivots.append(
                {
                    "index": index,
                    "confirmed_at_index": index + right,
                    "timestamp": candles[index]["timestamp"],
                    "price": high,
                    "kind": "HIGH",
                }
            )
        if sum(item["low"] == low for item in window) == 1:
            pivots.append(
                {
                    "index": index,
                    "confirmed_at_index": index + right,
                    "timestamp": candles[index]["timestamp"],
                    "price": low,
                    "kind": "LOW",
                }
            )
    return pivots


def _detect_tier(
    candles: list[dict[str, Any]],
    *,
    tier: Tier,
    left: int,
    right: int,
    min_displacement: float,
    average_body_period: int,
) -> tuple[list[dict[str, Any]], Trend]:
    pivots = _find_confirmed_pivots(candles, left, right)
    by_confirmation: dict[int, list[dict[str, Any]]] = {}
    for pivot in pivots:
        by_confirmation.setdefault(pivot["confirmed_at_index"], []).append(pivot)

    bodies = [abs(item["close"] - item["open"]) for item in candles]
    last_high: dict[str, Any] | None = None
    last_low: dict[str, Any] | None = None
    broken_highs: set[int] = set()
    broken_lows: set[int] = set()
    trend: Trend = "NEUTRAL"
    events: list[dict[str, Any]] = []

    for index, candle in enumerate(candles):
        for pivot in by_confirmation.get(index, []):
            if pivot["kind"] == "HIGH":
                last_high = pivot
            else:
                last_low = pivot

        start = max(0, index - average_body_period + 1)
        average_body = sum(bodies[start : index + 1]) / (index - start + 1)
        displacement_ratio = bodies[index] / max(average_body, 1e-12)
        close = candle["close"]

        direction: Literal["BULLISH", "BEARISH"] | None = None
        pivot = None
        if (
            last_high is not None
            and last_high["index"] not in broken_highs
            and close > last_high["price"]
        ):
            direction, pivot = "BULLISH", last_high
            broken_highs.add(last_high["index"])
        elif (
            last_low is not None
            and last_low["index"] not in broken_lows
            and close < last_low["price"]
        ):
            direction, pivot = "BEARISH", last_low
            broken_lows.add(last_low["index"])

        if direction is None or pivot is None:
            continue

        previous_trend = trend
        trend = direction
        if previous_trend in {"NEUTRAL", direction} or displacement_ratio < min_displacement:
            continue

        event_direction = "BULLISH_MSS" if direction == "BULLISH" else "BEARISH_MSS"
        events.append(
            {
                "tier": tier,
                "direction": event_direction,
                "index": index,
                "timestamp": candle["timestamp"],
                "broken_level": pivot["price"],
                "break_close": close,
                "pivot_index": pivot["index"],
                "pivot_timestamp": pivot["timestamp"],
                "pivot_confirmation_index": pivot["confirmed_at_index"],
                "pivot_confirmation_timestamp": candles[pivot["confirmed_at_index"]]["timestamp"],
                "displacement_ratio": displacement_ratio,
                "min_displacement": min_displacement,
                "break_basis": "candle_close",
                "status": "confirmed_close_break_with_displacement",
                "interpretation_status": "ohlc_derived_unverified",
            }
        )

    return events, trend


def detect_major_minor_mss(
    candles: list[dict[str, Any]],
    *,
    major_left: int = 6,
    major_right: int = 6,
    minor_left: int = 2,
    minor_right: int = 2,
    min_displacement: float = 1.0,
    average_body_period: int = 14,
) -> dict[str, Any]:
    """Detect independent major/external and minor/internal MSS from supplied OHLC.

    This module does not change or call the platform's BOS/CHoCH detector.
    Yahoo Finance fetching and plotting are intentionally kept outside the API layer.
    """
    if not candles:
        raise ValueError("candles must not be empty.")
    for name, value in (
        ("major_left", major_left),
        ("major_right", major_right),
        ("minor_left", minor_left),
        ("minor_right", minor_right),
        ("average_body_period", average_body_period),
    ):
        if value < 1:
            raise ValueError(f"{name} must be at least 1.")
    if min_displacement < 0:
        raise ValueError("min_displacement must be non-negative.")

    major_events, major_trend = _detect_tier(
        candles,
        tier="MAJOR_MSS",
        left=major_left,
        right=major_right,
        min_displacement=min_displacement,
        average_body_period=average_body_period,
    )
    minor_events, minor_trend = _detect_tier(
        candles,
        tier="MINOR_MSS",
        left=minor_left,
        right=minor_right,
        min_displacement=min_displacement,
        average_body_period=average_body_period,
    )
    events = sorted(major_events + minor_events, key=lambda item: (item["index"], item["tier"]))
    return {
        "schema_version": "major_minor_mss_v1",
        "source": "supplied_ohlc",
        "lookahead_used": False,
        "parameters": {
            "major_left": major_left,
            "major_right": major_right,
            "minor_left": minor_left,
            "minor_right": minor_right,
            "min_displacement": min_displacement,
            "average_body_period": average_body_period,
        },
        "summary": {
            "major_mss_count": len(major_events),
            "minor_mss_count": len(minor_events),
            "major_trend": major_trend,
            "minor_trend": minor_trend,
        },
        "events": events,
        "limitations": [
            "A pivot is usable only after its right-side confirmation bars have closed.",
            "Displacement is the current candle body divided by the rolling average body.",
            "MSS labels are OHLC-derived research evidence, not validated trade signals.",
            "This detector is separate from the existing BOS/CHoCH implementation.",
        ],
    }
