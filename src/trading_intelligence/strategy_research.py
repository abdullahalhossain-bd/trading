"""Causal multi-timeframe context and evidence-linked strategy hypotheses.

This module intentionally produces research candidates, never executable signals.
Higher-timeframe candles are visible only after their close timestamp.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from trading_intelligence.market_structure import analyze_market_structure


class StrategyResearchError(ValueError):
    """Raised when multi-timeframe research inputs are invalid."""


def _utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise StrategyResearchError(f"{field} must be a non-empty ISO-8601 string.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise StrategyResearchError(f"{field} must be ISO-8601.") from exc
    if parsed.tzinfo is None:
        raise StrategyResearchError(f"{field} must include a timezone.")
    return parsed.astimezone(UTC)


def analyze_multi_timeframe_structure(
    candles_by_timeframe: dict[str, list[dict[str, Any]]],
    *,
    timeframe_seconds: dict[str, int],
    as_of_timestamp: str,
    left_bars: int = 2,
    right_bars: int = 2,
) -> dict[str, Any]:
    """Analyze only fully closed candles at each timeframe as of a UTC instant.

    Candle timestamps represent bar-open times. A bar becomes observable at
    open_time + timeframe_seconds; an unfinished higher-timeframe candle is
    excluded even if its partial OHLC happens to be present in the input.
    """
    if not isinstance(candles_by_timeframe, dict) or not candles_by_timeframe:
        raise StrategyResearchError("candles_by_timeframe must be a non-empty object.")
    if set(candles_by_timeframe) != set(timeframe_seconds):
        raise StrategyResearchError("Every timeframe requires exactly one duration.")
    as_of = _utc(as_of_timestamp, "as_of_timestamp")
    results: dict[str, Any] = {}
    for timeframe, candles in candles_by_timeframe.items():
        seconds = timeframe_seconds[timeframe]
        if type(seconds) is not int or seconds <= 0:
            raise StrategyResearchError(f"timeframe_seconds[{timeframe}] must be positive.")
        if not isinstance(candles, list):
            raise StrategyResearchError(f"candles_by_timeframe[{timeframe}] must be a list.")
        closed = []
        for index, candle in enumerate(candles):
            if not isinstance(candle, dict):
                raise StrategyResearchError(f"{timeframe}[{index}] must be an object.")
            opened = _utc(candle.get("timestamp"), f"{timeframe}[{index}].timestamp")
            if opened + timedelta(seconds=seconds) <= as_of:
                closed.append(candle)
        if not closed:
            results[timeframe] = {
                "status": "insufficient_confirmed_history",
                "closed_candle_count": 0,
                "as_of_timestamp": as_of.isoformat(),
                "excluded_unclosed_count": len(candles),
                "analysis": None,
            }
            continue
        if len(closed) < left_bars + right_bars + 1:
            results[timeframe] = {
                "status": "insufficient_confirmed_history",
                "closed_candle_count": len(closed),
                "as_of_timestamp": as_of.isoformat(),
                "excluded_unclosed_count": len(candles) - len(closed),
                "analysis": None,
            }
            continue
        analysis = analyze_market_structure(closed, left_bars=left_bars, right_bars=right_bars)
        results[timeframe] = {
            "status": "analyzed",
            "closed_candle_count": len(closed),
            "last_closed_bar_timestamp": closed[-1]["timestamp"],
            "as_of_timestamp": as_of.isoformat(),
            "excluded_unclosed_count": len(candles) - len(closed),
            "analysis": analysis,
        }
    return {
        "schema_version": "multi_timeframe_structure_v1",
        "as_of_timestamp": as_of.isoformat(),
        "availability_policy": "bar_open_plus_timeframe_must_be_at_or_before_as_of",
        "timeframes": results,
        "interpretation_status": "research_context_only",
        "limitations": [
            "Only fully closed bars are included; partial higher-timeframe OHLC is excluded.",
            "All inputs must describe the same instrument and broker/feed.",
            "Timeframe alignment does not prove market-time synchronization with a video.",
            "Structure outputs are not trading signals or execution instructions.",
        ],
    }


def extract_strategy_hypotheses(
    structure_analysis: dict[str, Any],
    *,
    source_id: str,
    symbol: str,
    timeframe: str,
) -> dict[str, Any]:
    """Convert linked sweep/displacement/break sequences into auditable hypotheses.

    The output contains conditions and evidence references, not inferred entries,
    stops, targets, win probabilities, or trade instructions.
    """
    if not isinstance(structure_analysis, dict):
        raise StrategyResearchError("structure_analysis must be an object.")
    for field, value in (("source_id", source_id), ("symbol", symbol), ("timeframe", timeframe)):
        if not isinstance(value, str) or not value.strip():
            raise StrategyResearchError(f"{field} must be a non-empty string.")
    sequences = structure_analysis.get("inducement_sequences", [])
    if not isinstance(sequences, list):
        raise StrategyResearchError("inducement_sequences must be a list.")
    hypotheses = []
    for index, sequence in enumerate(sequences):
        if not isinstance(sequence, dict):
            raise StrategyResearchError(f"inducement_sequences[{index}] must be an object.")
        direction = sequence.get("direction")
        side = sequence.get("inducement_side")
        if direction not in {"bullish", "bearish"} or side not in {"buy_side", "sell_side"}:
            continue
        if (side, direction) not in {("sell_side", "bullish"), ("buy_side", "bearish")}:
            continue
        if sequence.get("status") != "candidate_sequence":
            continue
        sweep_index = sequence.get("sweep_index")
        displacement_index = sequence.get("displacement_index")
        break_index = sequence.get("structure_break_index")
        if not all(type(value) is int for value in (sweep_index, displacement_index, break_index)):
            continue
        if not sweep_index < displacement_index < break_index:
            continue
        hypotheses.append(
            {
                "hypothesis_id": f"{source_id}:{timeframe}:{index}",
                "name": f"{direction}_{side}_sweep_displacement_break",
                "direction": direction,
                "instrument": symbol,
                "timeframe": timeframe,
                "conditions": [
                    {
                        "type": "liquidity_sweep",
                        "side": side,
                        "evidence_index": sequence.get("sweep_index"),
                    },
                    {
                        "type": "directional_displacement",
                        "direction": direction,
                        "evidence_index": sequence.get("displacement_index"),
                    },
                    {
                        "type": "confirmed_structure_break",
                        "event_type": sequence.get("structure_event_type"),
                        "direction": direction,
                        "evidence_index": sequence.get("structure_break_index"),
                    },
                ],
                "evidence": {
                    "source_id": source_id,
                    "sweep_pool_id": sequence.get("sweep_pool_id"),
                    "sweep_timestamp": sequence.get("sweep_timestamp"),
                    "displacement_timestamp": sequence.get("displacement_timestamp"),
                    "structure_break_timestamp": sequence.get("structure_break_timestamp"),
                    "bars_from_sweep_to_break": sequence.get("bars_from_sweep_to_break"),
                },
                "status": "unvalidated_strategy_hypothesis",
                "required_validation": [
                    "independent market-data verification",
                    "explicit entry and exit rules",
                    "spread commission swap and slippage modelling",
                    "out-of-sample and walk-forward evaluation",
                    "minimum sample-size and robustness review",
                ],
            }
        )
    return {
        "schema_version": "strategy_hypotheses_v1",
        "source_id": source_id,
        "symbol": symbol,
        "timeframe": timeframe,
        "hypothesis_count": len(hypotheses),
        "hypotheses": hypotheses,
        "promotion_status": "human_review_required",
        "limitations": [
            "A detected sequence does not establish profitability or trader intent.",
            "No entry price, stop loss, take profit, position size or win rate is inferred.",
            "Unverified chart-derived OHLC must not be promoted to validated strategy evidence.",
        ],
    }


def compile_profile_to_backtest_rule(profile: Any, base_rule: dict[str, Any]) -> dict[str, Any]:
    """Compile a persisted TraderBehaviorProfile/dict into research guardrails."""
    from trading_intelligence.learning.trader_behavior_profile import TraderBehaviorProfile

    if isinstance(profile, dict):
        profile = TraderBehaviorProfile.from_dict(profile)
    if not isinstance(profile, TraderBehaviorProfile):
        raise TypeError("profile must be TraderBehaviorProfile or its serialized dictionary.")
    compiled = dict(base_rule)
    if profile.dominant_sessions:
        compiled["allowed_sessions"] = list(profile.dominant_sessions)
    if profile.dominant_styles:
        compiled["preferred_setup_styles"] = list(profile.dominant_styles)
    modifiers = profile.risk_modifiers or {}
    compiled["behavioral_guardrails"] = {
        "post_loss_cooldown_candles": modifiers.get("post_loss_cooldown_candles", 0),
        "max_consecutive_losses_per_session": modifiers.get("max_consecutive_losses_per_session"),
        "require_candle_close_confirmation": modifiers.get(
            "require_candle_close_confirmation",
            False,
        ),
    }
    compiled["behavior_profile_snapshot"] = {
        "trader_id": profile.trader_id,
        "video_count": len(profile.video_ids),
        "video_ids": list(profile.video_ids),
        "cue_counts": dict(profile.cue_counts),
        "cue_weights": dict(profile.cue_weights),
        "dominant_sessions": list(profile.dominant_sessions),
        "dominant_styles": list(profile.dominant_styles),
    }
    return compiled
