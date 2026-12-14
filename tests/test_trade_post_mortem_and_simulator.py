from trading_intelligence.learning.trade_post_mortem import (
    analyze_loss_post_mortem,
    extract_hinglish_trade_decisions,
)
from trading_intelligence.learning.trader_behavior_profile import TraderBehaviorProfile
from trading_intelligence.learning.trader_behavioral_playbook import TraderBehavioralPlaybook
from trading_intelligence.learning.trader_chart_simulator import analyze_chart_as_trader


def _sample_uptrend_candles():
    base = 2650.0
    candles = []
    for i in range(15):
        o = base + i * 2.0
        c = o + 1.8
        candles.append({"open": o, "high": c + 0.6, "low": o - 0.5, "close": c})
    return candles


def test_hinglish_decision_extraction():
    segments = [
        {"start_sec": 12.0, "text": "Abhi market choppy hai isliye entry nahi liya, wait kar rahe"},
        {"start_sec": 45.0, "text": "Yahan liquidity sweep ke baad buy kiya"},
        {"start_sec": 90.0, "text": "SL hit ho gaya kyunki tight SL rakha tha"},
    ]
    records = extract_hinglish_trade_decisions(segments, symbol="XAUUSD", timeframe="1h")
    assert [r.decision_type for r in records] == ["trade_skipped", "trade_taken", "loss_review"]


def test_dual_loss_post_mortem_detects_blind_spot():
    pm = analyze_loss_post_mortem(
        trader_id="goat_nfx",
        symbol="XAUUSDm",
        timeframe="H1",
        direction="SELL",
        entry_price=2680.0,
        stop_loss=2680.5,
        trader_stated_loss_reason="News spike hit my trade",
        market_candles=_sample_uptrend_candles(),
        revenge_risk=True,
    )
    assert "counter_trend_against_recent_structure" in pm.agent_independent_causes
    assert "tight_stop_loss_within_atr" in pm.agent_independent_causes
    assert pm.agreement_status == "blind_spot_detected"


def test_trader_chart_simulator_applies_profile_and_guardrails():
    profile = TraderBehaviorProfile(
        trader_id="goat_nfx",
        dominant_sessions=["london", "new_york"],
        dominant_styles=["smc"],
        risk_modifiers={"post_loss_cooldown_candles": 3},
    )
    playbook = TraderBehavioralPlaybook(
        trader_name="goat_nfx",
        preferred_sessions=["london"],
        entry_triggers=["bos"],
        confirmation_requirements=["mss"],
        invalidations=[],
        risk_rules=[],
        news_policy=None,
        break_even_trigger=None,
        partial_close_rule=None,
        max_losses_per_day=2,
        no_trade_conditions=["choppy"],
    )
    res = analyze_chart_as_trader(
        profile=profile,
        playbook=playbook,
        symbol="XAUUSDm",
        timeframe="H1",
        candles=_sample_uptrend_candles(),
        session="london",
        detected_structures=["bos"],
        past_loss_causes=["tight_stop_loss_within_atr"],
    )
    assert res.trader_would_take_trade is True
    assert res.predicted_action == "BUY"
    assert res.agent_guardrail_verdict == "CAUTION"
    assert any("tight SL" in w for w in res.agent_warnings)
