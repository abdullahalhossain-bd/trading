"""Evidence-backed reconstruction of trader decision processes.

Only explicitly supplied observations are reconstructed. Conflicts remain visible;
this module never silently resolves contradictory rules or invents missing steps.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Literal

from trading_intelligence.learning.trader_behavioral_playbook import TranscriptTurn

Decision = Literal["TAKE", "REJECT", "CONDITION"]
ExecutionStyle = Literal["AGGRESSIVE", "CONSERVATIVE", "HYBRID", "UNKNOWN"]
Uncertainty = Literal["LOW", "MEDIUM", "HIGH"]


@dataclass(frozen=True, slots=True)
class DecisionObservation:
    trader_id: str
    video_id: int
    setup_id: str
    market: str
    timeframe: str
    start_sec: float
    end_sec: float
    stage: str
    decision: Decision
    rationale: str
    quote: str
    rule_key: str | None = None
    rule_value: str | None = None
    execution_style: Literal["AGGRESSIVE", "CONSERVATIVE"] | None = None
    confidence: float = 1.0
    exception_for: str | None = None


def _validate(observations: list[DecisionObservation]) -> None:
    if not isinstance(observations, list) or not observations:
        raise ValueError("observations must be a non-empty list")
    for index, item in enumerate(observations):
        if not isinstance(item, DecisionObservation):
            raise ValueError(f"observations[{index}] must be DecisionObservation")
        if not item.trader_id.strip() or not item.setup_id.strip():
            raise ValueError(f"observations[{index}] requires trader_id and setup_id")
        if type(item.video_id) is not int or item.video_id < 0:
            raise ValueError(f"observations[{index}].video_id must be non-negative")
        if item.decision not in {"TAKE", "REJECT", "CONDITION"}:
            raise ValueError(f"observations[{index}] has invalid decision")
        if not item.stage.strip() or not item.rationale.strip() or not item.quote.strip():
            raise ValueError(f"observations[{index}] requires stage, rationale and quote")
        if (
            isinstance(item.start_sec, bool)
            or isinstance(item.end_sec, bool)
            or not isinstance(item.start_sec, (int, float))
            or not isinstance(item.end_sec, (int, float))
            or not isfinite(item.start_sec)
            or not isfinite(item.end_sec)
            or item.start_sec < 0
            or item.end_sec < item.start_sec
        ):
            raise ValueError(f"observations[{index}] has invalid timestamps")
        if not 0.0 <= item.confidence <= 1.0:
            raise ValueError(f"observations[{index}].confidence must be between 0 and 1")
        if (item.rule_key is None) != (item.rule_value is None):
            raise ValueError(f"observations[{index}] rule_key and rule_value must be paired")
        if item.exception_for is not None and not item.exception_for.strip():
            raise ValueError(f"observations[{index}].exception_for must be non-empty")


_STAGE_PATTERNS = {
    "MARKET_CONTEXT": re.compile(r"\b(context|daily bias|higher timeframe|htf)\b", re.I),
    "BIAS": re.compile(r"\b(bullish bias|bearish bias|directional bias|market bias)\b", re.I),
    "LIQUIDITY": re.compile(
        r"\b(liquidity|equal highs|equal lows|buy[- ]side|sell[- ]side|sweep)\b", re.I
    ),
    "SETUP": re.compile(r"\b(order block|fair value gap|fvg|ote|breaker|setup)\b", re.I),
    "CONFIRMATION": re.compile(
        r"\b(confirmation|choch|mss|displacement|engulfing|body close)\b", re.I
    ),
    "ENTRY": re.compile(r"\b(entry|enter|limit order|market order|buy|sell)\b", re.I),
    "RISK": re.compile(
        r"\b(stop loss|risk|invalidation|position size|risk[- ]to[- ]reward)\b", re.I
    ),
    "MANAGEMENT": re.compile(
        r"\b(break[- ]even|partial|trail|take profit|close the trade)\b", re.I
    ),
}
_REJECT = re.compile(
    r"\b(no trade|do not trade|don't trade|skip the trade|reject the setup|avoid trading)\b",
    re.I,
)
_TAKE = re.compile(
    r"\b(i take the trade|i enter|i buy|i sell|take this trade|enter long|enter short)\b",
    re.I,
)
_CONDITION = re.compile(
    r"\b(wait for|only if|unless|needs? confirmation|require[sd]? confirmation)\b", re.I
)
_AGGRESSIVE = re.compile(r"\b(blind limit|aggressive limit|direct touch|limit entry)\b", re.I)
_CONSERVATIVE = re.compile(
    r"\b(wait for confirmation|confirmation entry|after choch|after mss)\b", re.I
)


def extract_decision_observations(
    *,
    trader_id: str,
    video_id: int,
    market: str,
    timeframe: str,
    turns: list[TranscriptTurn],
) -> list[DecisionObservation]:
    """Extract explicit, timestamped decision cues; omit ambiguous statements."""
    if not trader_id.strip() or not market.strip() or not timeframe.strip():
        raise ValueError("trader_id, market and timeframe must be non-empty")
    if type(video_id) is not int or video_id < 0:
        raise ValueError("video_id must be a non-negative integer")
    if not isinstance(turns, list):
        raise ValueError("turns must be a list")
    observations = []
    for turn in turns:
        if not isinstance(turn, TranscriptTurn):
            raise ValueError("turns must contain TranscriptTurn values")
        text = turn.text.strip()
        if not text:
            continue
        decision = (
            "REJECT"
            if _REJECT.search(text)
            else "TAKE"
            if _TAKE.search(text)
            else "CONDITION"
            if _CONDITION.search(text)
            else None
        )
        if decision is None:
            continue
        exception_for = (
            "CONTEXT_DEPENDENT_RULE"
            if re.search(r"\b(except|unless|only when|however|in this case)\b", text, re.I)
            else None
        )
        stage = next(
            (name for name, pattern in _STAGE_PATTERNS.items() if pattern.search(text)),
            "DECISION",
        )
        execution_style = (
            "AGGRESSIVE"
            if _AGGRESSIVE.search(text)
            else "CONSERVATIVE"
            if _CONSERVATIVE.search(text)
            else None
        )
        rule_key = None
        rule_value = None
        if re.search(
            r"\b(avoid news|avoid red folder news|no trade during news|stay out during news)\b",
            text,
            re.I,
        ):
            rule_key, rule_value = "news_policy", "AVOID_NEWS"
        elif re.search(r"\b(trade news sweep|after news liquidity)\b", text, re.I):
            rule_key, rule_value = "news_policy", "TRADE_NEWS_SWEEP"
        observations.append(
            DecisionObservation(
                trader_id=trader_id,
                video_id=video_id,
                setup_id=f"{market.upper()}:{timeframe.upper()}:{video_id}",
                market=market.upper(),
                timeframe=timeframe.upper(),
                start_sec=float(turn.start_sec),
                end_sec=float(turn.end_sec),
                stage=stage,
                decision=decision,
                rationale=text,
                quote=text,
                rule_key=rule_key,
                rule_value=rule_value,
                execution_style=execution_style,
                confidence=0.7,
                exception_for=exception_for,
            )
        )
    return observations


def reconstruct_decision_profile(
    observations: list[DecisionObservation],
) -> dict:
    """Build setup-level decision paths, rule conflicts and execution profile."""
    _validate(observations)
    trader_ids = {item.trader_id for item in observations}
    if len(trader_ids) != 1:
        raise ValueError("all observations must belong to one trader")

    setups: dict[str, list[DecisionObservation]] = defaultdict(list)
    rules: dict[str, dict[str, list[DecisionObservation]]] = defaultdict(lambda: defaultdict(list))
    styles: set[str] = set()
    for item in observations:
        setups[item.setup_id].append(item)
        if item.rule_key is not None and item.rule_value is not None:
            rules[item.rule_key][item.rule_value].append(item)
        if item.execution_style is not None:
            styles.add(item.execution_style)

    execution_style: ExecutionStyle
    if len(styles) > 1:
        execution_style = "HYBRID"
    elif styles == {"AGGRESSIVE"}:
        execution_style = "AGGRESSIVE"
    elif styles == {"CONSERVATIVE"}:
        execution_style = "CONSERVATIVE"
    else:
        execution_style = "UNKNOWN"

    paths = []
    for setup_id, items in sorted(setups.items()):
        ordered = sorted(items, key=lambda item: (item.start_sec, item.end_sec, item.video_id))
        decisions = {item.decision for item in ordered}
        outcome = (
            "CONFLICTING_DECISIONS"
            if {"TAKE", "REJECT"} <= decisions
            else "TRADE_TAKEN"
            if "TAKE" in decisions
            else "TRADE_REJECTED"
            if "REJECT" in decisions
            else "UNRESOLVED"
        )
        paths.append(
            {
                "setup_id": setup_id,
                "market": ordered[0].market,
                "timeframe": ordered[0].timeframe,
                "outcome": outcome,
                "sequence": [asdict(item) for item in ordered],
            }
        )

    exceptions = [
        {
            "video_id": item.video_id,
            "start_sec": item.start_sec,
            "end_sec": item.end_sec,
            "applies_to": item.exception_for,
            "quote": item.quote,
            "confidence": item.confidence,
        }
        for item in observations
        if item.exception_for is not None
    ]
    conflicts = []
    for rule_key, values in sorted(rules.items()):
        if len(values) > 1:
            conflicts.append(
                {
                    "rule_key": rule_key,
                    "alternatives": [
                        {
                            "value": value,
                            "evidence": [
                                {
                                    "video_id": item.video_id,
                                    "start_sec": item.start_sec,
                                    "end_sec": item.end_sec,
                                    "quote": item.quote,
                                    "confidence": item.confidence,
                                }
                                for item in evidence
                            ],
                        }
                        for value, evidence in sorted(values.items())
                    ],
                    "resolution": "UNRESOLVED_REQUIRES_CONTEXT",
                }
            )

    mean_confidence = sum(item.confidence for item in observations) / len(observations)
    if conflicts or mean_confidence < 0.5 or len(observations) < 3:
        uncertainty: Uncertainty = "HIGH"
    elif mean_confidence < 0.8:
        uncertainty = "MEDIUM"
    else:
        uncertainty = "LOW"

    return {
        "trader_id": next(iter(trader_ids)),
        "execution_style": execution_style,
        "decision_paths": paths,
        "rule_conflicts": conflicts,
        "exceptions": exceptions,
        "uncertainty": {
            "level": uncertainty,
            "mean_evidence_confidence": round(mean_confidence, 4),
            "observation_count": len(observations),
            "limitations": (["conflicting rule evidence"] if conflicts else [])
            + (["limited observations"] if len(observations) < 3 else []),
        },
        "safety": {
            "evidence_backed_only": True,
            "conflicts_silently_resolved": False,
            "live_execution_enabled": False,
        },
    }
