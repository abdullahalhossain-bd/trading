"""Evidence-led Bull/Bear research workflow inspired by TradingAgents.

This module adapts the multi-agent separation-of-duties idea to this project's
verified MT5/video evidence model. It is intentionally deterministic in v1:
agents organize supplied evidence; they do not fabricate observations or call an
LLM. Unverified/conflicting evidence is visible but cannot create a directional edge.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from math import isfinite
from typing import Literal

Direction = Literal["bullish", "bearish", "neutral"]
EvidenceStatus = Literal["verified", "unverified", "conflicting"]


@dataclass(frozen=True, slots=True)
class MarketEvidence:
    """One timestamped claim from an upstream market-data/evidence validator."""

    evidence_id: str
    source: str
    statement: str
    direction: Direction
    status: EvidenceStatus
    confidence: float
    timestamp: str
    timeframe: str

    def __post_init__(self) -> None:
        for name in ("evidence_id", "source", "statement", "timeframe", "timestamp"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.direction not in {"bullish", "bearish", "neutral"}:
            raise ValueError("direction must be bullish, bearish or neutral")
        if self.status not in {"verified", "unverified", "conflicting"}:
            raise ValueError("status must be verified, unverified or conflicting")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not isfinite(self.confidence)
            or not 0.0 <= self.confidence <= 1.0
        ):
            raise ValueError("confidence must be finite and between 0 and 1")
        try:
            parsed = datetime.fromisoformat(self.timestamp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("timestamp must be ISO-8601") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("timestamp must include a timezone")


def _agent_case(
    role: str,
    items: list[MarketEvidence],
    opposing: list[MarketEvidence],
) -> dict:
    """Create an auditable agent brief using only evidence supplied to it."""
    return {
        "agent": role,
        "score": round(sum(item.confidence for item in items), 4),
        "evidence_ids": [item.evidence_id for item in items],
        "arguments": [
            {
                "claim": item.statement,
                "evidence_id": item.evidence_id,
                "source": item.source,
                "timestamp": item.timestamp,
                "timeframe": item.timeframe,
                "confidence": item.confidence,
            }
            for item in items
        ],
        "counter_evidence_ids": [item.evidence_id for item in opposing],
    }


def run_bull_bear_debate(
    evidence: list[MarketEvidence],
    *,
    minimum_score_margin: float = 0.15,
) -> dict:
    """Run deterministic Bull/Bear researchers and a neutral research judge.

    A directional result is a research lead only, not a trade signal. Confidence
    values must come from upstream validators; this function does not calibrate them.
    """
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("evidence must be a non-empty list")
    if any(not isinstance(item, MarketEvidence) for item in evidence):
        raise ValueError("evidence must contain MarketEvidence values")
    if len({item.evidence_id for item in evidence}) != len(evidence):
        raise ValueError("evidence_id values must be unique")
    if (
        isinstance(minimum_score_margin, bool)
        or not isinstance(minimum_score_margin, (int, float))
        or not isfinite(minimum_score_margin)
        or not 0.0 <= minimum_score_margin <= 1.0
    ):
        raise ValueError("minimum_score_margin must be between 0 and 1")

    verified = [item for item in evidence if item.status == "verified"]
    excluded = [item for item in evidence if item.status != "verified"]
    bull = [item for item in verified if item.direction == "bullish"]
    bear = [item for item in verified if item.direction == "bearish"]
    neutral = [item for item in verified if item.direction == "neutral"]
    bull_score = sum(item.confidence for item in bull)
    bear_score = sum(item.confidence for item in bear)
    total = bull_score + bear_score
    margin = abs(bull_score - bear_score) / total if total else 0.0

    if not verified or total == 0:
        decision, confidence = "BLOCKED_INSUFFICIENT_VERIFIED_EVIDENCE", 0.0
    elif margin < minimum_score_margin:
        decision, confidence = "NO_CLEAR_EDGE", round(margin, 4)
    elif bull_score > bear_score:
        decision, confidence = "BULLISH_EDGE", round(margin, 4)
    else:
        decision, confidence = "BEARISH_EDGE", round(margin, 4)

    return {
        "schema_version": "bull_bear_debate_v1",
        "bull_case": _agent_case("bull_researcher", bull, bear),
        "bear_case": _agent_case("bear_researcher", bear, bull),
        "judge": {
            "agent": "research_manager",
            "decision": decision,
            "confidence": confidence,
            "score_margin": round(margin, 4),
            "basis": "verified_evidence_weighted_by_upstream_confidence",
        },
        "neutral_evidence_ids": [item.evidence_id for item in neutral],
        "excluded_evidence": [
            {**asdict(item), "exclusion_reason": item.status}
            for item in excluded
        ],
        "verified_evidence_count": len(verified),
        "excluded_evidence_count": len(excluded),
        "limitations": [
            "v1 is deterministic evidence arbitration, not LLM-generated debate.",
            "Confidence is supplied by upstream validators and is not recalibrated.",
            "Historical or video-derived evidence is not automatically verified MT5 data.",
            "A research edge does not establish profitability or execution readiness.",
        ],
        "safety": {
            "research_only": True,
            "live_execution_enabled": False,
            "unverified_evidence_used_for_directional_score": False,
        },
    }
