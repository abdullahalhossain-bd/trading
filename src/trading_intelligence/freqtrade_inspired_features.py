"""Dependency-light, causal OHLCV features inspired by FreqAI feature engineering."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from math import cos, isfinite, log, pi, sin, sqrt
from typing import Any


class FeatureInputError(ValueError):
    """Invalid OHLCV input or feature configuration."""


def _utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise FeatureInputError(f"{field} must be an ISO-8601 timestamp.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise FeatureInputError(f"{field} must be ISO-8601.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise FeatureInputError(f"{field} must include a timezone.")
    return parsed.astimezone(UTC)


def _num(value: Any, field: str, *, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FeatureInputError(f"{field} must be numeric.")
    result = float(value)
    if not isfinite(result) or (non_negative and result < 0):
        raise FeatureInputError(f"{field} must be finite and non-negative.")
    return result


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _std(values: list[float]) -> float:
    avg = _mean(values)
    return sqrt(sum((value - avg) ** 2 for value in values) / len(values))


def _ema(values: list[float], period: int) -> list[float | None]:
    alpha = 2.0 / (period + 1)
    current = values[0]
    output = []
    for index, value in enumerate(values):
        current = value if index == 0 else alpha * value + (1 - alpha) * current
        output.append(current if index + 1 >= period else None)
    return output


def _rsi(values: list[float], period: int) -> list[float | None]:
    output: list[float | None] = [None] * len(values)
    if len(values) <= period:
        return output
    changes = [values[i] - values[i - 1] for i in range(1, len(values))]
    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]
    avg_gain, avg_loss = _mean(gains[:period]), _mean(losses[:period])
    for index in range(period, len(values)):
        if index > period:
            change_index = index - 1
            avg_gain = (avg_gain * (period - 1) + gains[change_index]) / period
            avg_loss = (avg_loss * (period - 1) + losses[change_index]) / period
        output[index] = (
            100.0 if avg_loss == 0 and avg_gain > 0
            else 50.0 if avg_loss == 0
            else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
        )
    return output


def build_causal_ohlcv_features(
    candles: list[dict[str, Any]],
    *,
    timeframe_seconds: int,
    as_of_timestamp: str | None = None,
    periods: tuple[int, ...] = (7, 14, 28),
) -> dict[str, Any]:
    """Build features using only each completed candle and its past.

    Candle timestamps are bar-open times. An as-of cutoff admits a bar only
    after its close. Missing volume is flagged, never fabricated.
    """
    if type(timeframe_seconds) is not int or timeframe_seconds <= 0:
        raise FeatureInputError("timeframe_seconds must be a positive integer.")
    if not isinstance(candles, list):
        raise FeatureInputError("candles must be a list.")
    if not periods or any(type(p) is not int or p < 2 for p in periods):
        raise FeatureInputError("periods must contain integers >= 2.")
    if len(set(periods)) != len(periods):
        raise FeatureInputError("periods must not contain duplicates.")
    as_of = _utc(as_of_timestamp, "as_of_timestamp") if as_of_timestamp else None

    rows: list[dict[str, Any]] = []
    previous = None
    excluded = 0
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise FeatureInputError(f"candles[{index}] must be an object.")
        opened = _utc(candle.get("timestamp"), f"candles[{index}].timestamp")
        if previous is not None and opened <= previous:
            raise FeatureInputError("Candle timestamps must be strictly increasing.")
        previous = opened
        closed_at = opened + timedelta(seconds=timeframe_seconds)
        if candle.get("is_closed") is False or (as_of and closed_at > as_of):
            excluded += 1
            continue
        row: dict[str, Any] = {"timestamp": opened, "available_at": closed_at}
        for field in ("open", "high", "low", "close"):
            row[field] = _num(candle.get(field), f"candles[{index}].{field}")
            if row[field] <= 0:
                raise FeatureInputError(f"candles[{index}].{field} must be positive.")
        if row["high"] < max(row["open"], row["close"], row["low"]):
            raise FeatureInputError(f"candles[{index}] has inconsistent OHLC.")
        if row["low"] > min(row["open"], row["close"], row["high"]):
            raise FeatureInputError(f"candles[{index}] has inconsistent OHLC.")
        volume = candle.get("volume", candle.get("tick_volume", candle.get("real_volume")))
        row["volume_missing"] = volume is None
        row["volume"] = 0.0 if volume is None else _num(
            volume, f"candles[{index}].volume", non_negative=True
        )
        rows.append(row)

    if not rows:
        return {
            "schema_version": "freqtrade_inspired_ohlcv_features_v1",
            "status": "no_completed_candles",
            "rows": [],
            "excluded_unclosed_count": excluded,
            "feature_names": [],
        }

    closes = [r["close"] for r in rows]
    volumes = [r["volume"] for r in rows]
    true_ranges = []
    returns: list[float | None] = []
    for i, row in enumerate(rows):
        prev_close = closes[i - 1] if i else closes[i]
        true_ranges.append(max(row["high"] - row["low"],
                               abs(row["high"] - prev_close),
                               abs(row["low"] - prev_close)))
        returns.append(None if i == 0 else closes[i] / closes[i - 1] - 1.0)

    emas = {p: _ema(closes, p) for p in periods}
    rsis = {p: _rsi(closes, p) for p in periods}
    names = [
        "return_1", "log_return_1", "range_pct", "body_pct",
        "upper_wick_pct", "lower_wick_pct", "close_location",
        "utc_hour_sin", "utc_hour_cos", "utc_weekday_sin", "utc_weekday_cos",
        "volume_missing", "relative_volume",
    ]
    for p in periods:
        names.extend([f"ema_gap_{p}", f"rsi_{p}", f"atr_pct_{p}", f"realized_volatility_{p}"])
    names.extend([f"return_lag_{lag}" for lag in (1, 2, 3)])

    output = []
    max_period = max(periods)
    for i, row in enumerate(rows):
        candle_range = row["high"] - row["low"]
        hour_angle = 2 * pi * (row["timestamp"].hour + row["timestamp"].minute / 60) / 24
        weekday_angle = 2 * pi * row["timestamp"].weekday() / 7
        volume_window = volumes[max(0, i - max_period + 1):i + 1]
        avg_volume = _mean(volume_window)
        f: dict[str, Any] = {
            "return_1": returns[i],
            "log_return_1": None if i == 0 else log(closes[i] / closes[i - 1]),
            "range_pct": candle_range / row["close"],
            "body_pct": (row["close"] - row["open"]) / row["open"],
            "upper_wick_pct": (row["high"] - max(row["open"], row["close"])) / row["close"],
            "lower_wick_pct": (min(row["open"], row["close"]) - row["low"]) / row["close"],
            "close_location": (
                0.5
                if candle_range == 0
                else (row["close"] - row["low"]) / candle_range
            ),
            "utc_hour_sin": sin(hour_angle), "utc_hour_cos": cos(hour_angle),
            "utc_weekday_sin": sin(weekday_angle), "utc_weekday_cos": cos(weekday_angle),
            "volume_missing": row["volume_missing"],
            "relative_volume": row["volume"] / avg_volume if avg_volume else None,
        }
        for p in periods:
            ema, rsi = emas[p][i], rsis[p][i]
            start = max(0, i - p + 1)
            tr_window = true_ranges[start:i + 1]
            ret_window = [v for v in returns[start:i + 1] if v is not None]
            f[f"ema_gap_{p}"] = None if ema is None else row["close"] / ema - 1
            f[f"rsi_{p}"] = rsi
            f[f"atr_pct_{p}"] = _mean(tr_window) / row["close"] if len(tr_window) == p else None
            f[f"realized_volatility_{p}"] = _std(ret_window) if len(ret_window) == p else None
        for lag in (1, 2, 3):
            f[f"return_lag_{lag}"] = returns[i - lag] if i - lag >= 0 else None
        output.append({
            "timestamp": row["timestamp"].isoformat(),
            "available_at": row["available_at"].isoformat(),
            "close": row["close"],
            "features": f,
            "ready": i >= max_period,
        })

    ready = sum(1 for row in output if row["ready"])
    return {
        "schema_version": "freqtrade_inspired_ohlcv_features_v1",
        "status": "ready" if ready else "warming_up",
        "timeframe_seconds": timeframe_seconds,
        "candle_count": len(rows),
        "excluded_unclosed_count": excluded,
        "warmup_candles": max_period + 1,
        "ready_row_count": ready,
        "feature_names": names,
        "rows": output,
        "causality": {
            "uses_future_candles": False,
            "uses_only_completed_candles": True,
            "feature_timestamp_semantics": "available at candle close",
            "future_targets_included": False,
        },
        "limitations": [
            "EMA is seeded from the first supplied close; provide warmup history.",
            "Missing volume is flagged and not imputed.",
            "Features are research inputs, not validated alpha or trade signals.",
        ],
    }
