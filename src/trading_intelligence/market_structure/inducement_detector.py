from typing import Any, Literal

from trading_intelligence.protected_levels import analyze_protected_levels

IDMKind = Literal["BULLISH_IDM", "BEARISH_IDM"]
SweepType = Literal["WICK_SWEEP", "BODY_BREAK", "UNSWEPT"]


def _find_internal_pivots(
    candles: list[dict[str, Any]], left: int, right: int
) -> tuple[dict[int, tuple[int, float]], dict[int, tuple[int, float]]]:
    """Return confirmation-index maps; equal-high/low ties are not pivots."""
    highs: dict[int, tuple[int, float]] = {}
    lows: dict[int, tuple[int, float]] = {}
    for index in range(left, len(candles) - right):
        window = candles[index - left : index + right + 1]
        high = float(candles[index]["high"])
        low = float(candles[index]["low"])
        if (
            high == max(float(item["high"]) for item in window)
            and sum(float(item["high"]) == high for item in window) == 1
        ):
            highs[index + right] = (index, high)
        if (
            low == min(float(item["low"]) for item in window)
            and sum(float(item["low"]) == low for item in window) == 1
        ):
            lows[index + right] = (index, low)
    return highs, lows


def _sweep_for_candidate(
    candles: list[dict[str, Any]], kind: IDMKind, price: float, start: int, end: int
) -> tuple[int, SweepType] | None:
    for index in range(start, end + 1):
        candle = candles[index]
        if kind == "BULLISH_IDM" and float(candle["low"]) < price:
            sweep_type: SweepType = (
                "WICK_SWEEP" if float(candle["close"]) >= price else "BODY_BREAK"
            )
            return index, sweep_type
        if kind == "BEARISH_IDM" and float(candle["high"]) > price:
            sweep_type = "WICK_SWEEP" if float(candle["close"]) <= price else "BODY_BREAK"
            return index, sweep_type
    return None


def detect_inducement(
    candles: list[dict[str, Any]],
    *,
    swing_left: int = 3,
    swing_right: int = 3,
    internal_left: int = 1,
    internal_right: int = 1,
) -> dict[str, Any]:
    """Detect the first confirmed internal pullback (IDM) after each protected BOS.

    BOS and protected levels are sourced from the dedicated protected-level
    detector. An IDM pivot is eligible only when its extreme formed after BOS,
    lies strictly inside the protected range, and is confirmed by right bars.
    Sweeps are classified by wick penetration versus candle close.
    """
    params = {
        "swing_left": swing_left,
        "swing_right": swing_right,
        "internal_left": internal_left,
        "internal_right": internal_right,
    }
    if any(value < 1 for value in params.values()):
        raise ValueError("All swing and internal pivot parameters must be at least 1.")

    # Reuse the same external BOS and protected-level rules to avoid drift.
    protected = analyze_protected_levels(
        candles,
        left_bars=swing_left,
        right_bars=swing_right,
    )
    internal_highs, internal_lows = _find_internal_pivots(candles, internal_left, internal_right)
    bos_by_index = {event["index"]: event for event in protected["bos_events"]}
    shifts_by_index: dict[int, list[dict[str, Any]]] = {}
    for event in protected["trend_shifts"]:
        shifts_by_index.setdefault(event["index"], []).append(event)

    trend: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"
    active_bos: dict[str, Any] | None = None
    active_idm: dict[str, Any] | None = None
    results: list[dict[str, Any]] = []

    def finalize_unswept() -> None:
        nonlocal active_idm
        if active_idm is not None:
            results.append(
                {**active_idm, "swept": False, "sweep_index": None, "sweep_type": "UNSWEPT"}
            )
            active_idm = None

    for index, candle in enumerate(candles):
        # A protected-level shift invalidates the prior trend's pending IDM.
        if index in shifts_by_index:
            finalize_unswept()
            active_bos = None
            if shifts_by_index[index][-1]["direction"] == "BEARISH_SHIFT":
                trend = "BEARISH"
            else:
                trend = "BULLISH"

        # New BOS starts a new IDM search and retires any prior candidate.
        if index in bos_by_index:
            finalize_unswept()
            event = bos_by_index[index]
            active_bos = event
            trend = "BULLISH" if event["direction"] == "BULLISH_BOS" else "BEARISH"

        # Track sweep of a previously confirmed IDM.
        if active_idm is not None:
            sweep = _sweep_for_candidate(
                candles, active_idm["kind"], active_idm["price"], index, index
            )
            if sweep is not None:
                sweep_index, sweep_type = sweep
                results.append(
                    {
                        **active_idm,
                        "swept": True,
                        "sweep_index": sweep_index,
                        "sweep_timestamp": candles[sweep_index]["timestamp"],
                        "sweep_type": sweep_type,
                    }
                )
                active_idm = None

        if active_bos is None or active_idm is not None:
            continue

        if trend == "BULLISH":
            pivot = internal_lows.get(index)
            protected_price = active_bos["new_protected_low"]
            if pivot is None:
                continue
            pivot_index, price = pivot
            if pivot_index <= active_bos["index"] or price <= protected_price:
                continue
            kind: IDMKind = "BULLISH_IDM"
        elif trend == "BEARISH":
            pivot = internal_highs.get(index)
            protected_price = active_bos["new_protected_high"]
            if pivot is None:
                continue
            pivot_index, price = pivot
            if pivot_index <= active_bos["index"] or price >= protected_price:
                continue
            kind = "BEARISH_IDM"
        else:
            continue

        candidate = {
            "kind": kind,
            "price": price,
            "pivot_index": pivot_index,
            "pivot_timestamp": candles[pivot_index]["timestamp"],
            "confirmation_index": index,
            "confirmation_timestamp": candle["timestamp"],
            "bos_index": active_bos["index"],
            "bos_timestamp": active_bos["timestamp"],
            "protected_level": protected_price,
            "swept": False,
            "sweep_index": None,
            "sweep_type": "UNSWEPT",
        }
        # A pivot can be swept during its right-bar confirmation window.
        # Report the earliest sweep, but only publish it at confirmation time.
        sweep = _sweep_for_candidate(candles, kind, price, pivot_index + 1, index)
        if sweep is not None:
            sweep_index, sweep_type = sweep
            results.append(
                {
                    **candidate,
                    "swept": True,
                    "sweep_index": sweep_index,
                    "sweep_timestamp": candles[sweep_index]["timestamp"],
                    "sweep_type": sweep_type,
                }
            )
        else:
            active_idm = candidate

    finalize_unswept()
    results.sort(key=lambda event: (event["confirmation_index"], event["pivot_index"]))
    return {
        "schema_version": "smc_inducement_v1",
        "source": "supplied_ohlc",
        "lookahead_used": False,
        "parameters": params,
        "current_trend": trend,
        "candidate_count": len(results),
        "swept_count": sum(event["swept"] for event in results),
        "unswept_count": sum(not event["swept"] for event in results),
        "events": results,
        "limitations": [
            "IDM is an OHLC-derived heuristic and needs labeled TradingView validation.",
            "Only the first confirmed qualifying internal pullback per BOS is selected.",
            "A sweep is a price penetration; it does not prove institutional intent.",
            "Protected BOS and trend shifts follow protected_levels.py semantics.",
        ],
    }
