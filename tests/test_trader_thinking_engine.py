from __future__ import annotations

import pytest

from trading_intelligence.learning.trader_thinking_engine import (
    DecisionObservation,
    reconstruct_decision_profile,
)


def observation(**overrides):
    values = {
        "trader_id": "gold_trader",
        "video_id": 1,
        "setup_id": "gold_sweep_01",
        "market": "XAUUSD",
        "timeframe": "5M",
        "start_sec": 10.0,
        "end_sec": 12.0,
        "stage": "LIQUIDITY",
        "decision": "CONDITION",
        "rationale": "Wait for liquidity sweep",
        "quote": "I wait for the sell-side liquidity sweep.",
        "rule_key": "news_policy",
        "rule_value": "AVOID_NEWS",
        "execution_style": None,
        "confidence": 0.95,
    }
    values.update(overrides)
    return DecisionObservation(**values)


def test_reconstructs_ordered_decision_sequence_and_trade_outcome():
    items = [
        observation(start_sec=20, end_sec=22, stage="ENTRY", decision="TAKE"),
        observation(start_sec=10, stage="BIAS"),
    ]
    profile = reconstruct_decision_profile(items)
    path = profile["decision_paths"][0]
    assert [step["stage"] for step in path["sequence"]] == ["BIAS", "ENTRY"]
    assert path["outcome"] == "TRADE_TAKEN"
    assert profile["safety"]["live_execution_enabled"] is False


def test_preserves_conflicting_rules_with_video_evidence():
    items = [
        observation(video_id=1, rule_value="AVOID_NEWS"),
        observation(video_id=2, rule_value="TRADE_NEWS_SWEEP", start_sec=30, end_sec=32),
    ]
    profile = reconstruct_decision_profile(items)
    conflict = profile["rule_conflicts"][0]
    assert conflict["rule_key"] == "news_policy"
    assert len(conflict["alternatives"]) == 2
    assert conflict["resolution"] == "UNRESOLVED_REQUIRES_CONTEXT"
    assert profile["uncertainty"]["level"] == "HIGH"


def test_distinguishes_aggressive_conservative_and_hybrid_styles():
    assert (
        reconstruct_decision_profile([observation(execution_style="AGGRESSIVE")])["execution_style"]
        == "AGGRESSIVE"
    )
    assert (
        reconstruct_decision_profile([observation(execution_style="CONSERVATIVE")])[
            "execution_style"
        ]
        == "CONSERVATIVE"
    )
    assert (
        reconstruct_decision_profile(
            [
                observation(execution_style="AGGRESSIVE"),
                observation(video_id=2, execution_style="CONSERVATIVE"),
            ]
        )["execution_style"]
        == "HYBRID"
    )


def test_rejects_mixed_trader_profiles_and_invalid_timestamps():
    with pytest.raises(ValueError, match="one trader"):
        reconstruct_decision_profile(
            [
                observation(),
                observation(trader_id="another_trader"),
            ]
        )
    with pytest.raises(ValueError, match="timestamps"):
        reconstruct_decision_profile([observation(start_sec=20, end_sec=10)])


def test_extracts_only_explicit_decision_cues_from_timestamped_transcript():
    from trading_intelligence.learning.trader_behavioral_playbook import TranscriptTurn
    from trading_intelligence.learning.trader_thinking_engine import (
        extract_decision_observations,
    )

    turns = [
        TranscriptTurn(1, 3, "I wait for confirmation after the liquidity sweep."),
        TranscriptTurn(4, 6, "I enter long after the MSS confirmation."),
        TranscriptTurn(7, 8, "Gold is interesting today."),
    ]
    observations = extract_decision_observations(
        trader_id="gold_trader",
        video_id=7,
        market="XAUUSD",
        timeframe="5M",
        turns=turns,
    )
    assert len(observations) == 2
    assert observations[0].decision == "CONDITION"
    assert observations[0].stage == "LIQUIDITY"
    assert observations[0].execution_style == "CONSERVATIVE"
    assert observations[1].decision == "TAKE"


def test_preserves_take_and_reject_conflict_for_same_setup():
    profile = reconstruct_decision_profile(
        [
            observation(decision="TAKE", start_sec=10),
            observation(decision="REJECT", start_sec=20, end_sec=22, video_id=2),
        ]
    )
    assert profile["decision_paths"][0]["outcome"] == "CONFLICTING_DECISIONS"
    assert len(profile["decision_paths"][0]["sequence"]) == 2


def test_keeps_context_specific_exceptions_with_quote_and_timestamp():
    profile = reconstruct_decision_profile(
        [
            observation(
                quote="I usually avoid news, except when trading the post-news liquidity sweep.",
                exception_for="CONTEXT_DEPENDENT_RULE",
            )
        ]
    )
    assert profile["exceptions"][0]["applies_to"] == "CONTEXT_DEPENDENT_RULE"
    assert profile["exceptions"][0]["video_id"] == 1
