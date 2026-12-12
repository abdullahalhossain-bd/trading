"""Unit tests for auto_self_learning.py."""

from trading_intelligence.learning.auto_self_learning import (
    BacktestSummary,
    LearnedRuleRecord,
    run_auto_self_learning_step,
)


def test_auto_promotion_on_verified_chart_and_backtest() -> None:
    existing = {
        "mentor_1::BOS": LearnedRuleRecord(
            rule_id="r1",
            speaker_id="mentor_1",
            concept="BOS",
            rule_signature="close_above_swing_high",
            confidence=0.60,
            supporting_videos=1,
        )
    }
    report, updated_kb = run_auto_self_learning_step(
        video_id=10,
        speaker_id="mentor_1",
        candidate_rules=[
            {"rule_id": "r2", "concept": "BOS", "rule_signature": "close_above_swing_high"}
        ],
        reconciliation_correct=9,
        reconciliation_total=10,
        backtest=BacktestSummary(
            total_trades=35, win_rate=0.58, profit_factor=1.85, max_drawdown=0.09
        ),
        existing_knowledge=existing,
    )
    rule = updated_kb["mentor_1::BOS"]
    assert report.backtest_passed is True
    assert report.live_execution_enabled is False
    assert rule.supporting_videos == 2
    assert rule.confidence >= 0.80
    assert rule.status == "verified_research_knowledge"


def test_cross_video_contradiction_flags_review() -> None:
    existing = {
        "mentor_1::MSS": LearnedRuleRecord(
            rule_id="r1",
            speaker_id="mentor_1",
            concept="MSS",
            rule_signature="body_close_break",
            confidence=0.75,
            supporting_videos=2,
        )
    }
    report, updated_kb = run_auto_self_learning_step(
        video_id=11,
        speaker_id="mentor_1",
        candidate_rules=[
            {"rule_id": "r3", "concept": "MSS", "rule_signature": "wick_only_break"}
        ],
        reconciliation_correct=8,
        reconciliation_total=10,
        backtest=BacktestSummary(
            total_trades=30, win_rate=0.52, profit_factor=1.50, max_drawdown=0.11
        ),
        existing_knowledge=existing,
    )
    rule = updated_kb["mentor_1::MSS"]
    assert len(report.contradictions) == 1
    assert rule.contradiction_count == 1
    assert rule.status == "contradiction_needs_review"
    assert rule.confidence < 0.75


def test_no_promotion_without_backtest_or_independent_video() -> None:
    report, knowledge = run_auto_self_learning_step(
        video_id=12,
        speaker_id="mentor_1",
        candidate_rules=[
            {"rule_id": "r4", "concept": "BOS", "rule_signature": "close_above_swing_high"}
        ],
        reconciliation_correct=10,
        reconciliation_total=10,
        backtest=None,
        existing_knowledge={},
    )
    assert report.backtest_passed is False
    assert report.promoted_rule_ids == []
    assert knowledge["mentor_1::BOS"].status == "research_candidate"
    assert report.live_execution_enabled is False


def test_reprocessing_same_video_does_not_increase_support() -> None:
    existing = {
        "mentor_1::BOS": LearnedRuleRecord(
            rule_id="r1",
            speaker_id="mentor_1",
            concept="BOS",
            rule_signature="close_above_swing_high",
            confidence=0.70,
            supporting_videos=2,
            source_video_ids=(10, 11),
        )
    }
    _, knowledge = run_auto_self_learning_step(
        video_id=11,
        speaker_id="mentor_1",
        candidate_rules=[
            {"rule_id": "r2", "concept": "BOS", "rule_signature": "close_above_swing_high"}
        ],
        reconciliation_correct=10,
        reconciliation_total=10,
        backtest=BacktestSummary(35, 0.58, 1.85, 0.09),
        existing_knowledge=existing,
    )
    assert knowledge["mentor_1::BOS"].supporting_videos == 2
