from __future__ import annotations

import pytest

from trading_intelligence.governance.risk_gate import RiskGate
from trading_intelligence.learning.bull_bear_debate import (
    MarketEvidence,
    run_bull_bear_debate,
)


def evidence(evidence_id: str, direction: str, **overrides):
    values = {
        "evidence_id": evidence_id,
        "source": "exness_mt5",
        "statement": f"Verified {direction} structure evidence",
        "direction": direction,
        "status": "verified",
        "confidence": 0.9,
        "timestamp": "2026-12-14T00:00:00Z",
        "timeframe": "M1",
    }
    values.update(overrides)
    return MarketEvidence(**values)


def test_debate_keeps_both_cases_and_excludes_unverified_data():
    result = run_bull_bear_debate([
        evidence("bull-1", "bullish"),
        evidence("bear-1", "bearish"),
        evidence("video-1", "bullish", status="unverified"),
    ])
    assert result["bull_case"]["evidence_ids"] == ["bull-1"]
    assert result["bear_case"]["evidence_ids"] == ["bear-1"]
    assert result["excluded_evidence_count"] == 1
    assert result["judge"]["decision"] == "NO_CLEAR_EDGE"
    assert result["safety"]["live_execution_enabled"] is False


def test_unverified_video_observation_cannot_create_edge():
    result = run_bull_bear_debate([evidence("v1", "bullish", status="unverified")])
    assert result["judge"]["decision"] == "BLOCKED_INSUFFICIENT_VERIFIED_EVIDENCE"
    assert result["bull_case"]["score"] == 0


def test_verified_directional_evidence_can_create_research_edge():
    result = run_bull_bear_debate([
        evidence("b1", "bullish"),
        evidence("b2", "bullish"),
        evidence("n1", "neutral"),
    ])
    assert result["judge"]["decision"] == "BULLISH_EDGE"
    assert result["judge"]["confidence"] > 0


def test_evidence_validation_rejects_invalid_values_and_duplicate_ids():
    with pytest.raises(ValueError):
        evidence("bad", "bullish", confidence=1.5)
    with pytest.raises(ValueError):
        evidence("bad", "bullish", timestamp="not-a-date")
    with pytest.raises(ValueError, match="unique"):
        run_bull_bear_debate([evidence("same", "bullish"), evidence("same", "bearish")])


def test_research_gate_only_promotes_shadow_backtest_and_fails_closed():
    checks = {
        "mt5_time_verified": True,
        "spread_within_limit": True,
        "margin_sufficient": True,
        "minimum_lot_feasible": True,
        "shadow_backtest_verified": True,
    }
    gate = RiskGate()
    allowed = gate.evaluate_research_proposal(
        debate_decision="BULLISH_EDGE",
        proposal_direction="bullish",
        risk_pct=0.5,
        reward_risk=2.0,
        checks=checks,
    )
    assert allowed.status == "approved_for_shadow_backtest"
    assert allowed.execution_enabled is False

    checks["spread_within_limit"] = False
    denied = gate.evaluate_research_proposal(
        debate_decision="BULLISH_EDGE",
        proposal_direction="bullish",
        risk_pct=0.5,
        reward_risk=2.0,
        checks=checks,
    )
    assert denied.status == "blocked"
    assert "spread_within_limit" in denied.reasons
    assert denied.execution_enabled is False


def test_research_gate_rejects_mismatch_and_unsafe_risk_reward():
    result = RiskGate().evaluate_research_proposal(
        debate_decision="BULLISH_EDGE",
        proposal_direction="bearish",
        risk_pct=2.0,
        reward_risk=1.0,
        checks={},
    )
    assert result.status == "blocked"
    assert "proposal_direction_mismatch" in result.reasons
    assert "risk_pct_exceeds_limit" in result.reasons
    assert "reward_risk_below_minimum" in result.reasons
