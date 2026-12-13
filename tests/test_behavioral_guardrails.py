from trading_intelligence.behavioral_guardrails import (
    apply_behavioral_guardrails,
    compare_raw_vs_guardrailed_backtest,
)


def _signals():
    return [
        {"timestamp": "2026-01-01T08:00:00Z", "direction": "long"},
        {"timestamp": "2026-01-01T08:01:00Z", "direction": "long"},
        {"timestamp": "2026-01-01T08:02:00Z", "direction": "long"},
    ]


def test_session_filter_and_candle_close_confirmation():
    signals = _signals()
    signals[1]["candle_closed_confirmed"] = False
    kept, skipped = apply_behavioral_guardrails(
        signals,
        {
            "allowed_sessions": ["london"],
            "behavioral_guardrails": {"require_candle_close_confirmation": True},
        },
    )
    assert [item["timestamp"] for item in kept] == [
        "2026-01-01T08:00:00Z",
        "2026-01-01T08:02:00Z",
    ]
    assert skipped[0]["skip_reason"] == "missing_candle_close_confirmation"


def test_post_loss_cooldown_uses_raw_baseline_trade_outcomes():
    signals = _signals()
    outcomes = {signals[0]["timestamp"]: -1.0}
    kept, skipped = apply_behavioral_guardrails(
        signals,
        {"behavioral_guardrails": {"post_loss_cooldown_candles": 1}},
        outcomes,
    )
    assert [item["timestamp"] for item in kept] == [
        signals[0]["timestamp"],
        signals[2]["timestamp"],
    ]
    assert skipped[0]["skip_reason"] == "post_loss_cooldown"


def test_compare_returns_raw_guarded_reports_and_delta():
    signals = _signals()

    def runner(_candles, selected, _rule):
        return {
            "win_rate": 0.5 if len(selected) == 2 else 1.0,
            "net_pnl": float(len(selected)),
            "trades": [
                {"signal_timestamp": signals[0]["timestamp"], "net_pnl": -1.0}
            ] if len(selected) == 3 else [],
        }

    result = compare_raw_vs_guardrailed_backtest(
        [{"timestamp": "unused"}],
        signals,
        {"behavioral_guardrails": {"post_loss_cooldown_candles": 1}},
        runner,
    )
    assert result["status"] == "research_only"
    assert result["guardrailed_behavior"]["skipped_count"] == 1
    assert result["delta"]["net_return_diff"] == -1.0
    assert result["live_execution_enabled"] is False
