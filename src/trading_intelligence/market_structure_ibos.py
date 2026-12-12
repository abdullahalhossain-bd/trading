from typing import Any, Literal

PivotKind = Literal["HIGH", "LOW"]
IBOSDirection = Literal["BULLISH_IBOS", "BEARISH_IBOS"]


def _find_confirmed_pivots(
    candles: list[dict[str, Any]], left: int, right: int
) -> list[dict[str, Any]]:
    """Find unique-window pivots, usable only after right-side confirmation bars."""
    pivots: list[dict[str, Any]] = []
    for index in range(left, len(candles) - right):
        window = candles[index - left : index + right + 1]
        high = candles[index]["high"]
        low = candles[index]["low"]
        if (
            high == max(item["high"] for item in window)
            and sum(item["high"] == high for item in window) == 1
        ):
            pivots.append(
                {
                    "index": index,
                    "confirmed_at_index": index + right,
                    "timestamp": candles[index]["timestamp"],
                    "price": high,
                    "kind": "HIGH",
                }
            )
        if (
            low == min(item["low"] for item in window)
            and sum(item["low"] == low for item in window) == 1
        ):
            pivots.append(
                {
                    "index": index,
                    "confirmed_at_index": index + right,
                    "timestamp": candles[index]["timestamp"],
                    "price": low,
                    "kind": "LOW",
                }
            )
    return sorted(pivots, key=lambda pivot: (pivot["confirmed_at_index"], pivot["index"]))


def detect_internal_bos(
    candles: list[dict[str, Any]],
    *,
    external_left: int = 8,
    external_right: int = 8,
    internal_left: int = 2,
    internal_right: int = 2,
    require_body_close: bool = True,
) -> dict[str, Any]:
    """Detect internal pivot breaks strictly inside the active external swing range.

    This is a separate i-BOS evidence layer. It does not modify the platform's
    existing BOS/CHoCH detector or infer trade entries.
    """
    if not candles:
        raise ValueError("candles must not be empty.")
    for name, value in (
        ("external_left", external_left),
        ("external_right", external_right),
        ("internal_left", internal_left),
        ("internal_right", internal_right),
    ):
        if value < 1:
            raise ValueError(f"{name} must be at least 1.")

    for index, candle in enumerate(candles):
        try:
            values = [float(candle[key]) for key in ("open", "high", "low", "close")]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"candle {index} must contain numeric OHLC values.") from exc
        open_, high, low, close = values
        if low > min(open_, close) or high < max(open_, close) or low > high:
            raise ValueError(f"candle {index} has inconsistent OHLC values.")
        if "timestamp" not in candle:
            raise ValueError(f"candle {index} is missing timestamp.")

    external = _find_confirmed_pivots(candles, external_left, external_right)
    internal = _find_confirmed_pivots(candles, internal_left, internal_right)
    external_by_confirmation: dict[int, list[dict[str, Any]]] = {}
    internal_by_confirmation: dict[int, list[dict[str, Any]]] = {}
    for pivot in external:
        external_by_confirmation.setdefault(pivot["confirmed_at_index"], []).append(pivot)
    for pivot in internal:
        internal_by_confirmation.setdefault(pivot["confirmed_at_index"], []).append(pivot)

    ext_high: dict[str, Any] | None = None
    ext_low: dict[str, Any] | None = None
    int_high: dict[str, Any] | None = None
    int_low: dict[str, Any] | None = None
    broken_highs: set[int] = set()
    broken_lows: set[int] = set()
    events: list[dict[str, Any]] = []

    for index, candle in enumerate(candles):
        previous_range = (
            ext_high["index"] if ext_high else None,
            ext_low["index"] if ext_low else None,
        )
        for pivot in external_by_confirmation.get(index, []):
            if pivot["kind"] == "HIGH":
                ext_high = pivot
            else:
                ext_low = pivot
        current_range = (
            ext_high["index"] if ext_high else None,
            ext_low["index"] if ext_low else None,
        )
        if current_range != previous_range:
            int_high = None
            int_low = None

        if ext_high is None or ext_low is None or ext_low["price"] >= ext_high["price"]:
            continue

        # When an external boundary is confirmed, internal pivots confirmed
        # earlier in the active range must become eligible immediately. They
        # were causally known already; dropping them would miss valid i-BOS.
        if current_range != previous_range:
            range_start = max(ext_high["index"], ext_low["index"])
            eligible = [
                pivot
                for pivot in internal
                if pivot["confirmed_at_index"] <= index
                and pivot["index"] > range_start
                and ext_low["price"] < pivot["price"] < ext_high["price"]
            ]
            for pivot in eligible:
                target = int_high if pivot["kind"] == "HIGH" else int_low
                if target is None or pivot["index"] > target["index"]:
                    if pivot["kind"] == "HIGH":
                        int_high = pivot
                    else:
                        int_low = pivot

        for pivot in internal_by_confirmation.get(index, []):
            if ext_low["price"] < pivot["price"] < ext_high["price"]:
                if pivot["kind"] == "HIGH":
                    int_high = pivot
                else:
                    int_low = pivot

        close = float(candle["close"])
        high = float(candle["high"])
        low = float(candle["low"])
        if not ext_low["price"] <= close <= ext_high["price"]:
            int_high = None
            int_low = None
            continue

        candidates = (
            (
                int_high,
                "BULLISH_IBOS",
                close > int_high["price"] if int_high else False,
                high > int_high["price"] if int_high else False,
                broken_highs,
            ),
            (
                int_low,
                "BEARISH_IBOS",
                close < int_low["price"] if int_low else False,
                low < int_low["price"] if int_low else False,
                broken_lows,
            ),
        )
        for pivot, direction, close_break, wick_break, broken in candidates:
            if pivot is None or pivot["index"] in broken:
                continue
            if not (close_break if require_body_close else wick_break):
                continue
            if direction == "BULLISH_IBOS" and close >= ext_high["price"]:
                continue
            if direction == "BEARISH_IBOS" and close <= ext_low["price"]:
                continue
            broken.add(pivot["index"])
            pivot_confirmation_timestamp = candles[pivot["confirmed_at_index"]]["timestamp"]
            events.append(
                {
                    "event_type": direction,
                    "direction": direction,
                    "index": index,
                    "timestamp": candle["timestamp"],
                    "broken_level": pivot["price"],
                    "break_close": close,
                    "break_basis": "candle_close" if require_body_close else "wick",
                    "pivot_index": pivot["index"],
                    "pivot_timestamp": pivot["timestamp"],
                    "pivot_confirmation_index": pivot["confirmed_at_index"],
                    "pivot_confirmation_timestamp": pivot_confirmation_timestamp,
                    "external_high": ext_high["price"],
                    "external_low": ext_low["price"],
                    "external_high_pivot_index": ext_high["index"],
                    "external_low_pivot_index": ext_low["index"],
                    "status": "confirmed_internal_break_inside_external_range",
                    "interpretation_status": "ohlc_derived_unverified",
                }
            )

    events.sort(key=lambda event: (event["index"], event["direction"]))
    return {
        "schema_version": "internal_bos_v1",
        "source": "supplied_ohlc",
        "lookahead_used": False,
        "parameters": {
            "external_left": external_left,
            "external_right": external_right,
            "internal_left": internal_left,
            "internal_right": internal_right,
            "require_body_close": require_body_close,
        },
        "summary": {
            "external_pivot_count": len(external),
            "internal_pivot_count": len(internal),
            "ibos_count": len(events),
            "bullish_ibos_count": sum(e["direction"] == "BULLISH_IBOS" for e in events),
            "bearish_ibos_count": sum(e["direction"] == "BEARISH_IBOS" for e in events),
        },
        "events": events,
        "limitations": [
            "External and internal pivots are available only after right-side confirmation bars.",
            "i-BOS requires the close to remain strictly inside the active external range.",
            (
                "When wick mode is selected, wick penetration triggers the break but close must "
                "remain inside the external range."
            ),
            (
                "The detector is OHLC-derived and has not been validated against labeled "
                "TradingView charts."
            ),
            "This layer does not change the existing BOS/CHoCH detector or produce trade signals.",
        ],
    }
