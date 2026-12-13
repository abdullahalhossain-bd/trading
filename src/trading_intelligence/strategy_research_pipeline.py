"""Orchestrate closed-bar structure and causal OHLCV features into research hypotheses."""

from __future__ import annotations

from typing import Any

from trading_intelligence.freqtrade_inspired_features import build_causal_ohlcv_features
from trading_intelligence.strategy_research import (
    StrategyResearchError,
    analyze_multi_timeframe_structure,
    extract_strategy_hypotheses,
)


def build_strategy_research_package(
    candles_by_timeframe: dict[str, list[dict[str, Any]]],
    *,
    timeframe_seconds: dict[str, int],
    as_of_timestamp: str,
    symbol: str,
    source_id: str,
    left_bars: int = 2,
    right_bars: int = 2,
    include_feature_rows: bool = False,
) -> dict[str, Any]:
    """Build a reproducible research package; never emits executable orders."""
    for field, value in (("symbol", symbol), ("source_id", source_id)):
        if not isinstance(value, str) or not value.strip():
            raise StrategyResearchError(f"{field} must be a non-empty string.")
    structure = analyze_multi_timeframe_structure(
        candles_by_timeframe,
        timeframe_seconds=timeframe_seconds,
        as_of_timestamp=as_of_timestamp,
        left_bars=left_bars,
        right_bars=right_bars,
    )
    hypotheses = []
    timeframe_summaries = {}
    feature_sets = {}
    for timeframe, result in structure["timeframes"].items():
        analysis = result["analysis"]
        features = build_causal_ohlcv_features(
            candles_by_timeframe[timeframe],
            timeframe_seconds=timeframe_seconds[timeframe],
            as_of_timestamp=as_of_timestamp,
        )
        feature_sets[timeframe] = {
            "schema_version": features["schema_version"],
            "status": features["status"],
            "candle_count": features.get("candle_count", 0),
            "excluded_unclosed_count": features["excluded_unclosed_count"],
            "ready_row_count": features.get("ready_row_count", 0),
            "warmup_candles": features.get("warmup_candles"),
            "feature_names": features["feature_names"],
            "rows": features["rows"] if include_feature_rows else None,
            "causality": features.get("causality", {
                "uses_future_candles": False,
                "uses_only_completed_candles": True,
                "future_targets_included": False,
            }),
        }
        timeframe_summaries[timeframe] = {
            "status": result["status"],
            "closed_candle_count": result["closed_candle_count"],
            "excluded_unclosed_count": result["excluded_unclosed_count"],
            "structure_bias": (
                analysis["summary"]["structure_bias"] if analysis is not None else None
            ),
            "structure_break_count": (
                analysis["summary"]["structure_break_count"] if analysis is not None else 0
            ),
            "inducement_sequence_count": (
                analysis["summary"]["inducement_sequence_count"] if analysis is not None else 0
            ),
        }
        if analysis is None:
            continue
        extracted = extract_strategy_hypotheses(
            analysis,
            source_id=source_id,
            symbol=symbol,
            timeframe=timeframe,
        )
        hypotheses.extend(extracted["hypotheses"])
    return {
        "schema_version": "strategy_research_package_v2",
        "source_id": source_id,
        "symbol": symbol,
        "as_of_timestamp": structure["as_of_timestamp"],
        "timeframes": timeframe_summaries,
        "feature_engineering": {
            "backend": "freqtrade_inspired_causal_ohlcv_v1",
            "timeframes": feature_sets,
            "feature_rows_included": include_feature_rows,
        },
        "hypothesis_count": len(hypotheses),
        "hypotheses": hypotheses,
        "promotion_status": "human_review_required",
        "execution_eligible": False,
        "limitations": [
            "Only fully closed bars are analyzed at the requested as-of timestamp.",
            "All timeframes must refer to the same symbol, broker feed and price basis.",
            "Chart/video playback time is not interchangeable with broker market time.",
            "A candidate sequence is not a validated trading edge.",
            "Feature engineering does not create labels, predictions or executable signals.",
        ],
    }
