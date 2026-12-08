from __future__ import annotations  # isort: skip_file

from collections import Counter
from math import isfinite
from typing import Any


# fmt: off

DETECTOR_VERSION = "ohlc_rule_based_candlesticks_v1"


def _shape(candle: dict[str, Any]) -> dict[str, float | bool]:
    open_price = candle["open"]
    high = candle["high"]
    low = candle["low"]
    close = candle["close"]
    candle_range = high - low
    body = abs(close - open_price)
    return {
        "range": candle_range,
        "body": body,
        "body_ratio": body / candle_range if candle_range else 0.0,
        "upper_wick": high - max(open_price, close),
        "lower_wick": min(open_price, close) - low,
        "body_top": max(open_price, close),
        "body_bottom": min(open_price, close),
        "bullish": close > open_price,
        "bearish": close < open_price,
    }


def detect_candlestick_patterns(candles: list[dict[str, Any]]) -> dict[str, Any]:
    """Detect deterministic OHLC candlestick candidates without future candles."""
    if not isinstance(candles, list) or len(candles) < 1:
        raise ValueError("At least one candle is required.")
    if len(candles) > 10000:
        raise ValueError("At most 10000 candles can be analyzed per request.")

    normalized: list[dict[str, Any]] = []
    previous_timestamp: str | None = None
    for index, candle in enumerate(candles):
        timestamp = candle.get("timestamp")
        if not isinstance(timestamp, str) or not timestamp.strip():
            raise ValueError(f"candles[{index}].timestamp must be a non-empty string.")
        if previous_timestamp is not None and timestamp <= previous_timestamp:
            raise ValueError("Candle timestamps must be strictly increasing and unique.")
        previous_timestamp = timestamp
        values: dict[str, float] = {}
        for field in ("open", "high", "low", "close"):
            try:
                value = float(candle[field])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"candles[{index}].{field} must be numeric.") from exc
            if not isfinite(value):
                raise ValueError(f"candles[{index}].{field} must be finite.")
            values[field] = value
        if values["high"] < max(values["open"], values["close"], values["low"]):
            raise ValueError(f"candles[{index}].high is inconsistent with OHLC values.")
        if values["low"] > min(values["open"], values["close"], values["high"]):
            raise ValueError(f"candles[{index}].low is inconsistent with OHLC values.")
        normalized.append({"timestamp": timestamp, **values})

    shapes = [_shape(candle) for candle in normalized]
    events: list[dict[str, Any]] = []

    def emit(index: int, name: str, direction: str, rule: str) -> None:
        candle = normalized[index]
        shape = shapes[index]
        events.append(
            {
                "pattern": name,
                "direction": direction,
                "index": index,
                "timestamp": candle["timestamp"],
                "body_ratio": round(float(shape["body_ratio"]), 6),
                "rule": rule,
                "status": "ohlc_pattern_candidate",
                "interpretation_status": "ohlc_derived_unverified",
            }
        )

    for index, (candle, shape) in enumerate(zip(normalized, shapes, strict=True)):
        candle_range = float(shape["range"])
        body = float(shape["body"])
        upper = float(shape["upper_wick"])
        lower = float(shape["lower_wick"])
        body_ratio = float(shape["body_ratio"])
        bullish = bool(shape["bullish"])
        bearish = bool(shape["bearish"])

        if candle_range > 0:
            if body_ratio <= 0.10:
                if lower <= candle_range * 0.10 and upper >= candle_range * 0.60:
                    emit(index, "gravestone_doji", "bearish", "doji body; upper wick >= 60% of range")  # noqa: E501
                elif upper <= candle_range * 0.10 and lower >= candle_range * 0.60:
                    emit(index, "dragonfly_doji", "bullish", "doji body; lower wick >= 60% of range")  # noqa: E501
                else:
                    emit(index, "doji", "neutral", "real body <= 10% of candle range")
            elif body_ratio <= 0.30 and upper > body and lower > body:
                emit(index, "spinning_top", "neutral", "body <= 30%; both wicks exceed body")
            if body_ratio >= 0.90:
                if bullish:
                    emit(index, "bullish_marubozu", "bullish", "real body >= 90% of range")
                elif bearish:
                    emit(index, "bearish_marubozu", "bearish", "real body >= 90% of range")

            if index >= 3 and body_ratio <= 0.35:
                prior_closes = [normalized[j]["close"] for j in range(index - 3, index)]
                downtrend = prior_closes[0] > prior_closes[1] > prior_closes[2]
                uptrend = prior_closes[0] < prior_closes[1] < prior_closes[2]
                if lower >= max(body * 2.0, candle_range * 0.50) and upper <= max(body, candle_range * 0.10):  # noqa: E501
                    if downtrend:
                        emit(index, "hammer", "bullish", "long lower wick after three declining closes")  # noqa: E501
                    elif uptrend:
                        emit(index, "hanging_man", "bearish", "long lower wick after three rising closes")  # noqa: E501
                if upper >= max(body * 2.0, candle_range * 0.50) and lower <= max(body, candle_range * 0.10):  # noqa: E501
                    if downtrend:
                        emit(index, "inverted_hammer", "bullish", "long upper wick after three declining closes")  # noqa: E501
                    elif uptrend:
                        emit(index, "shooting_star", "bearish", "long upper wick after three rising closes")  # noqa: E501

        if index == 0:
            continue
        previous = normalized[index - 1]
        previous_shape = shapes[index - 1]
        previous_bullish = bool(previous_shape["bullish"])
        previous_bearish = bool(previous_shape["bearish"])
        previous_top = float(previous_shape["body_top"])
        previous_bottom = float(previous_shape["body_bottom"])
        current_top = float(shape["body_top"])
        current_bottom = float(shape["body_bottom"])

        if candle["high"] < previous["high"] and candle["low"] > previous["low"]:
            emit(index, "inside_bar", "neutral", "current high and low remain inside previous range")  # noqa: E501
        elif candle["high"] > previous["high"] and candle["low"] < previous["low"]:
            emit(index, "outside_bar", "neutral", "current high and low exceed previous range")

        if bullish and previous_bearish and current_bottom <= previous_bottom and current_top >= previous_top:  # noqa: E501
            emit(index, "bullish_engulfing", "bullish", "bullish real body engulfs previous bearish body")  # noqa: E501
        elif bearish and previous_bullish and current_bottom <= previous_bottom and current_top >= previous_top:  # noqa: E501
            emit(index, "bearish_engulfing", "bearish", "bearish real body engulfs previous bullish body")  # noqa: E501

        if bullish and previous_bearish and current_bottom > previous_bottom and current_top < previous_top:  # noqa: E501
            emit(index, "bullish_harami", "bullish", "bullish real body is inside previous bearish body")  # noqa: E501
        elif bearish and previous_bullish and current_bottom > previous_bottom and current_top < previous_top:  # noqa: E501
            emit(index, "bearish_harami", "bearish", "bearish real body is inside previous bullish body")  # noqa: E501

        midpoint = (previous["open"] + previous["close"]) / 2
        if previous_bearish and bullish and candle["open"] <= previous["close"] and midpoint < candle["close"] < previous["open"]:  # noqa: E501
            emit(index, "piercing_line", "bullish", "bullish close crosses prior bearish body midpoint")  # noqa: E501
        if previous_bullish and bearish and candle["open"] >= previous["close"] and previous["open"] < candle["close"] < midpoint:  # noqa: E501
            emit(index, "dark_cloud_cover", "bearish", "bearish close crosses prior bullish body midpoint")  # noqa: E501

        if index >= 2:
            first = normalized[index - 2]
            first_shape = shapes[index - 2]
            middle_small = float(previous_shape["body_ratio"]) <= 0.30
            first_midpoint = (first["open"] + first["close"]) / 2
            if bool(first_shape["bearish"]) and middle_small and bullish and candle["close"] > first_midpoint:  # noqa: E501
                emit(index, "morning_star", "bullish", "bearish candle, small middle body, bullish close above first midpoint")  # noqa: E501
            if bool(first_shape["bullish"]) and middle_small and bearish and candle["close"] < first_midpoint:  # noqa: E501
                emit(index, "evening_star", "bearish", "bullish candle, small middle body, bearish close below first midpoint")  # noqa: E501

        if index >= 2:
            first_shape = shapes[index - 2]
            if (
                bool(first_shape["bullish"])
                and previous_bullish
                and bullish
                and normalized[index - 2]["close"] < previous["close"] < candle["close"]
                and all(float(shapes[j]["body_ratio"]) >= 0.50 for j in (index - 2, index - 1, index))  # noqa: E501
                and normalized[index - 2]["open"] <= previous["open"] <= normalized[index - 2]["close"]  # noqa: E501
                and previous["open"] <= candle["open"] <= previous["close"]
            ):
                emit(index, "three_white_soldiers", "bullish", "three rising bullish candles with opens inside prior bodies")  # noqa: E501
            if (
                bool(first_shape["bearish"])
                and previous_bearish
                and bearish
                and normalized[index - 2]["close"] > previous["close"] > candle["close"]
                and all(float(shapes[j]["body_ratio"]) >= 0.50 for j in (index - 2, index - 1, index))  # noqa: E501
                and normalized[index - 2]["close"] <= previous["open"] <= normalized[index - 2]["open"]  # noqa: E501
                and previous["close"] <= candle["open"] <= previous["open"]
            ):
                emit(index, "three_black_crows", "bearish", "three falling bearish candles with opens inside prior bodies")  # noqa: E501

    counts = Counter(event["pattern"] for event in events)
    return {
        "detector": DETECTOR_VERSION,
        "source": "supplied_ohlc",
        "source_preserved": True,
        "lookahead_used": False,
        "candle_count": len(normalized),
        "pattern_count": len(events),
        "pattern_type_count": len(counts),
        "pattern_counts": dict(sorted(counts.items())),
        "patterns": events,
        "interpretation_status": "ohlc_derived_unverified",
    }
