"""Conservative cross-video self-learning for research knowledge only.

This module never enables execution. Promotion requires independent video support,
strong chart reconciliation, and a passing shadow-backtest summary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BacktestSummary:
    total_trades: int
    win_rate: float
    profit_factor: float
    max_drawdown: float


@dataclass
class LearnedRuleRecord:
    rule_id: str
    speaker_id: str
    concept: str
    rule_signature: str
    confidence: float
    supporting_videos: int = 1
    status: str = "research_candidate"
    contradiction_count: int = 0
    source_video_ids: tuple[int, ...] = field(default_factory=tuple)


@dataclass
class AutoSelfLearningReport:
    video_id: int
    reconciliation_match_rate: float
    backtest_passed: bool
    promoted_rule_ids: list[str] = field(default_factory=list)
    contradictions: list[dict[str, Any]] = field(default_factory=list)
    live_execution_enabled: bool = False


def _backtest_passes(summary: BacktestSummary | None) -> bool:
    if summary is None:
        return False
    values = (
        summary.win_rate,
        summary.profit_factor,
        summary.max_drawdown,
    )
    if not all(isinstance(value, (int, float)) for value in values):
        return False
    if summary.total_trades < 30:
        return False
    if not 0 <= summary.win_rate <= 1 or summary.profit_factor < 0:
        return False
    if not 0 <= summary.max_drawdown <= 1:
        return False
    meets_win_rate = summary.win_rate >= 0.55
    meets_profit_factor = summary.profit_factor >= 1.5
    meets_drawdown_limit = summary.max_drawdown <= 0.12
    return all((meets_win_rate, meets_profit_factor, meets_drawdown_limit))


def run_auto_self_learning_step(
    *,
    video_id: int,
    speaker_id: str,
    candidate_rules: list[dict[str, Any]],
    reconciliation_correct: int,
    reconciliation_total: int,
    backtest: BacktestSummary | None,
    existing_knowledge: dict[str, LearnedRuleRecord],
) -> tuple[AutoSelfLearningReport, dict[str, LearnedRuleRecord]]:
    """Update research confidence using verified inputs; never authorize live execution."""
    if isinstance(video_id, bool) or not isinstance(video_id, int) or video_id < 1:
        raise ValueError("video_id must be a positive integer")
    if not speaker_id.strip():
        raise ValueError("speaker_id must not be empty")
    if reconciliation_total < 0 or reconciliation_correct < 0:
        raise ValueError("reconciliation counts cannot be negative")
    if reconciliation_correct > reconciliation_total:
        raise ValueError("reconciliation_correct cannot exceed reconciliation_total")

    match_rate = reconciliation_correct / reconciliation_total if reconciliation_total else 0.0
    backtest_passed = _backtest_passes(backtest)
    report = AutoSelfLearningReport(
        video_id=video_id,
        reconciliation_match_rate=match_rate,
        backtest_passed=backtest_passed,
    )
    updated = dict(existing_knowledge)

    for candidate in candidate_rules:
        if not isinstance(candidate, dict):
            continue
        concept = str(candidate.get("concept") or "").strip().upper()
        signature = str(candidate.get("rule_signature") or "").strip()
        rule_id = str(candidate.get("rule_id") or "").strip()
        if not concept or not signature or not rule_id:
            continue
        key = f"{speaker_id}::{concept}"
        current = updated.get(key)
        if current is None:
            updated[key] = LearnedRuleRecord(
                rule_id=rule_id,
                speaker_id=speaker_id,
                concept=concept,
                rule_signature=signature,
                confidence=min(0.65, 0.15 + 0.1 * (match_rate if reconciliation_total else 0)),
                supporting_videos=1,
                source_video_ids=(video_id,),
            )
            continue

        if current.rule_signature != signature:
            current.contradiction_count += 1
            current.confidence = max(0.0, current.confidence - 0.15)
            current.status = "contradiction_needs_review"
            report.contradictions.append(
                {
                    "key": key,
                    "existing_signature": current.rule_signature,
                    "candidate_signature": signature,
                    "video_id": video_id,
                    "status": "contradiction_needs_review",
                }
            )
            continue

        if video_id not in current.source_video_ids:
            current.supporting_videos += 1
            current.source_video_ids = (*current.source_video_ids, video_id)

        if (
            current.status != "contradiction_needs_review"
            and current.supporting_videos >= 2
            and match_rate >= 0.90
            and backtest_passed
        ):
            current.confidence = max(current.confidence, 0.80)
            current.status = "verified_research_knowledge"
            report.promoted_rule_ids.append(current.rule_id)
        elif current.status != "contradiction_needs_review":
            current.confidence = max(
                current.confidence,
                min(0.79, 0.60 + 0.10 * match_rate),
            )

    # This flag is deliberately constant; learned knowledge cannot control execution.
    report.live_execution_enabled = False
    return report, updated
