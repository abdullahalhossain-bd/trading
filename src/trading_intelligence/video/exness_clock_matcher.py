"""Conservative candle-shape matching against historical Exness MT5 candles.

A successful match is clock evidence only; it does not validate strategy rules
or manufacture backtest signals.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import isfinite
from typing import Any

from trading_intelligence.market_data.mt5 import EXNESS_DEMO_SYMBOLS
from trading_intelligence.video.market_data import MetaTrader5HistoricalCandleProvider


@dataclass(frozen=True)
class ClockMatchResult:
    matched: bool
    market_time_utc: str | None
    confidence: float
    matched_candles: list[dict[str, Any]]
    broker_symbol: str
    reason: str | None = None
    second_best_confidence: float = 0.0
    uniqueness_margin: float = 0.0


def resolve_exness_symbol(symbol: str) -> str:
    original = symbol.strip()
    clean = original.upper()
    configured_values = {value.upper(): value for value in EXNESS_DEMO_SYMBOLS.values()}
    if clean in configured_values:
        return configured_values[clean]
    return EXNESS_DEMO_SYMBOLS.get(clean, original)


def _candle_signature(candle: dict[str, Any]) -> tuple[int, float, float]:
    values = [float(candle[key]) for key in ("open", "high", "low", "close")]
    if not all(isfinite(value) for value in values):
        raise ValueError("Candle OHLC values must be finite.")
    o, h, low, close = values
    if h < max(o, low, close) or low > min(o, h, close):
        raise ValueError("Candle OHLC values are inconsistent.")
    span = max(h - low, 1e-12)
    return (1 if close > o else -1 if close < o else 0,
            abs(close - o) / span, (h - max(o, close)) / span)


def _window_similarity(
    video_shapes: Sequence[dict[str, Any]],
    mt5_window: Sequence[dict[str, Any]],
) -> float:
    if len(video_shapes) != len(mt5_window) or not video_shapes:
        return 0.0
    score = 0.0
    for video_candle, market_candle in zip(video_shapes, mt5_window, strict=False):
        vd, vb, vw = _candle_signature(video_candle)
        md, mb, mw = _candle_signature(market_candle)
        score += 0.5 * (vd == md) + 0.3 * max(0.0, 1.0 - abs(vb - mb))
        score += 0.2 * max(0.0, 1.0 - abs(vw - mw))
    return score / len(video_shapes)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("anchor_hint_utc must be timezone-aware.")
    return value.astimezone(UTC)


def find_matching_exness_timestamp(
    symbol: str,
    timeframe: str,
    anchor_hint_utc: datetime,
    video_candle_shapes: Sequence[dict[str, Any]],
    *,
    lookback_days: int = 14,
    min_confidence: float = 0.82,
    min_uniqueness_margin: float = 0.015,
    provider: MetaTrader5HistoricalCandleProvider | None = None,
) -> ClockMatchResult:
    """Find a unique, high-confidence consecutive candle window near a date hint."""
    broker_symbol = resolve_exness_symbol(symbol)
    if len(video_candle_shapes) < 5:
        return ClockMatchResult(False, None, 0.0, [], broker_symbol,
                                "insufficient_video_candle_shapes")
    if not 1 <= lookback_days <= 3650:
        raise ValueError("lookback_days must be between 1 and 3650.")
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be between 0 and 1.")
    if min_uniqueness_margin < 0:
        raise ValueError("min_uniqueness_margin cannot be negative.")

    end_utc = _utc(anchor_hint_utc)
    start_utc = end_utc - timedelta(days=lookback_days)
    owned_provider = provider is None
    mt5_provider = provider or MetaTrader5HistoricalCandleProvider()
    try:
        candles = mt5_provider.fetch_candles(
            symbol=broker_symbol,
            start_utc=start_utc,
            end_utc=end_utc,
            timeframe=timeframe,
        )
    finally:
        if owned_provider:
            mt5_provider.close()

    if len(candles) < len(video_candle_shapes):
        return ClockMatchResult(False, None, 0.0, [], broker_symbol,
                                "broker_returned_insufficient_candles")

    win_len = len(video_candle_shapes)
    ranked: list[tuple[float, int]] = []
    for idx in range(len(candles) - win_len + 1):
        try:
            score = _window_similarity(video_candle_shapes, candles[idx:idx + win_len])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        ranked.append((score, idx))
    ranked.sort(reverse=True)
    if not ranked:
        return ClockMatchResult(False, None, 0.0, [], broker_symbol,
                                "no_valid_candle_windows")
    best_score, best_idx = ranked[0]
    second_score = ranked[1][0] if len(ranked) > 1 else 0.0
    margin = best_score - second_score
    if best_score < min_confidence:
        reason = "no_confident_chart_match_found"
    elif margin < min_uniqueness_margin:
        reason = "ambiguous_chart_match"
    else:
        reason = None
    if reason:
        return ClockMatchResult(False, None, round(best_score, 4), [], broker_symbol,
                                reason, round(second_score, 4), round(margin, 4))

    matched = candles[best_idx:best_idx + win_len]
    anchor = matched[-1].get("open_time") or matched[-1].get("timestamp")
    if isinstance(anchor, datetime):
        if anchor.tzinfo is None or anchor.utcoffset() is None:
            return ClockMatchResult(False, None, round(best_score, 4), [], broker_symbol,
                                    "broker_timestamp_missing_timezone",
                                    round(second_score, 4), round(margin, 4))
        anchor = anchor.astimezone(UTC).isoformat()
    if not isinstance(anchor, str) or not anchor.strip():
        return ClockMatchResult(False, None, round(best_score, 4), [], broker_symbol,
                                "broker_timestamp_missing", round(second_score, 4),
                                round(margin, 4))
    return ClockMatchResult(True, anchor, round(best_score, 4), matched, broker_symbol,
                            None, round(second_score, 4), round(margin, 4))
