"""Connect verified MT5 OHLC structure to research-only Bull/Bear debate.

Trader behaviour is attached as context, not treated as market evidence or a
directional signal. A missing human-validated trade proposal always blocks the
independent research gate.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from trading_intelligence.governance.risk_gate import RiskGate
from trading_intelligence.learning.bull_bear_debate import (
    MarketEvidence,
    run_bull_bear_debate,
)
from trading_intelligence.market_structure.market_structure import analyze_market_structure


def run_verified_mt5_debate(
    candles: list[dict[str, Any]],
    *,
    symbol: str,
    timeframe: str,
    market_time_verified: bool,
    trader_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Debate confirmed close-based structure breaks from verified broker candles.

    The uniform evidence confidence of 1.0 represents admitted source provenance,
    not predictive probability. It only gives each verified structure event equal
    weight; no model confidence or trade expectancy is inferred.
    """
    if market_time_verified is not True:
        return {
            "status": "blocked_unverified_market_time",
            "reason": "A fully verified market-clock mapping is required.",
            "live_execution_enabled": False,
        }
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol must be non-empty")
    if not isinstance(timeframe, str) or not timeframe.strip():
        raise ValueError("timeframe must be non-empty")
    if not isinstance(candles, list) or len(candles) < 7:
        return {
            "status": "blocked_insufficient_mt5_candles",
            "reason": "At least seven timestamped MT5 candles are required.",
            "live_execution_enabled": False,
        }

    normalized: list[dict[str, Any]] = []
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise ValueError(f"candles[{index}] must be an object")
        timestamp = candle.get("timestamp", candle.get("open_time"))
        if not isinstance(timestamp, str) or not timestamp.strip():
            raise ValueError(f"candles[{index}] requires a timestamp")
        try:
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"candles[{index}] timestamp must be ISO-8601") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"candles[{index}] timestamp must include a timezone")
        normalized.append({**candle, "timestamp": parsed.isoformat()})

    structure = analyze_market_structure(normalized, left_bars=1, right_bars=1)
    evidence: list[MarketEvidence] = []
    for index, event in enumerate(structure.get("structure_breaks", [])):
        direction = event.get("direction")
        timestamp = event.get("break_timestamp")
        if (
            direction not in {"bullish", "bearish"}
            or event.get("status") != "confirmed_close_break"
            or not isinstance(timestamp, str)
        ):
            continue
        evidence.append(
            MarketEvidence(
                evidence_id=f"mt5-{symbol}-{timeframe}-break-{index}",
                source="verified_mt5_historical_ohlc",
                statement=(
                    f"{event['event_type']} {direction} close-break at "
                    f"{event.get('broken_level')}."
                ),
                direction=direction,
                status="verified",
                confidence=1.0,
                timestamp=timestamp,
                timeframe=timeframe,
            )
        )

    if not evidence:
        evidence.append(
            MarketEvidence(
                evidence_id=f"mt5-{symbol}-{timeframe}-no-break",
                source="verified_mt5_historical_ohlc",
                statement="No confirmed close-based structure break in the analyzed candle window.",
                direction="neutral",
                status="verified",
                confidence=1.0,
                timestamp=normalized[-1]["timestamp"],
                timeframe=timeframe,
            )
        )

    debate = run_bull_bear_debate(evidence)
    gate = RiskGate().evaluate_research_proposal(
        debate_decision=debate["judge"]["decision"],
        proposal_direction="neutral",
        risk_pct=0.0,
        reward_risk=0.0,
        checks={},
    )
    profile = trader_profile if isinstance(trader_profile, dict) else {}
    return {
        "status": "completed_needs_review",
        "market": symbol,
        "timeframe": timeframe,
        "market_time_verified": True,
        "market_data_source": "verified_mt5_historical_ohlc",
        "structure_event_count": len(evidence),
        "debate": debate,
        "trader_context": {
            "decision_profile": profile.get("decision_profile"),
            "playbook": profile.get("playbook"),
            "used_as_directional_evidence": False,
        },
        "trade_proposal": {
            "status": "awaiting_human_validated_proposal",
            "direction": None,
            "reason": (
                "Trader profile is descriptive; no validated entry, stop, "
                "target or risk proposal is inferred."
            ),
        },
        "independent_risk_gate": {
            "status": "blocked",
            "reasons": list(gate.reasons) + [
                "human_validated_trade_proposal_missing",
                "entry_stop_target_and_risk_inputs_missing",
            ],
            "execution_enabled": False,
            "shadow_backtest_enabled": False,
        },
        "safety": {
            "research_only": True,
            "live_execution_enabled": False,
            "paper_trading_enabled": False,
            "unverified_video_evidence_used_for_directional_score": False,
        },
    }
