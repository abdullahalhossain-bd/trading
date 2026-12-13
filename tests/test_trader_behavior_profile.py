from trading_intelligence.learning.trader_behavior_profile import (
    TraderBehaviorProfile,
    aggregate_trader_behavior_profile,
)
from trading_intelligence.strategy_research import compile_profile_to_backtest_rule


def test_profile_aggregates_confidence_and_skips_duplicate_video():
    first = aggregate_trader_behavior_profile(
        "speaker-1",
        [
            {
                "video_id": "v1",
                "segments": [
                    {
                        "behavior_cues": [
                            {"cue": "fomo", "confidence": 0.5},
                            "patience",
                        ],
                        "trading_rules": [
                            {
                                "rule_key": "london_breakout",
                                "session": "london",
                                "style": "breakout",
                                "confidence": 0.8,
                            }
                        ],
                    }
                ],
            }
        ],
    )
    updated = aggregate_trader_behavior_profile(
        "speaker-1",
        [
            {"video_id": "v1", "segments": [{"behavior_cues": ["fomo"]}]},
            {
                "video_id": "v2",
                "segments": [
                    {
                        "behavior_cues": [
                            {"cue": "fomo", "confidence": 1.0}
                        ],
                        "trading_rules": [
                            {
                                "rule_key": "london_breakout",
                                "session": "london",
                                "style": "breakout",
                                "confidence": 1.0,
                            }
                        ],
                    }
                ],
            },
        ],
        existing_profile=first,
    )
    assert updated.video_ids == ['v1', 'v2']
    assert updated.cue_counts['fomo'] == 2
    assert updated.cue_weights['fomo'] == 1.5
    assert updated.recurring_rules[0]['occurrences'] == 2


def test_profile_compiles_to_backtest_rule():
    profile = TraderBehaviorProfile(
        trader_id="speaker-1",
        video_ids=["v1"],
        dominant_sessions=["london"],
        dominant_styles=["breakout"],
        risk_modifiers={
            "post_loss_cooldown_candles": 3,
            "require_candle_close_confirmation": True,
        },
    )
    result = compile_profile_to_backtest_rule(profile, {"risk": 0.01})
    assert result['allowed_sessions'] == ['london']
    assert result['preferred_setup_styles'] == ['breakout']
    assert result['behavioral_guardrails']['post_loss_cooldown_candles'] == 3
    assert result['behavior_profile_snapshot']['trader_id'] == 'speaker-1'
