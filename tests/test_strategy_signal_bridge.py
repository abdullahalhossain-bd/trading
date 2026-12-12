from __future__ import annotations

from trading_intelligence.strategy_signal_bridge import (
    LearnedStrategySpec,
    generate_signals_from_strategy,
    run_strategy_backtest_bridge,
    save_learned_strategy_to_registry,
)


def _spec(**overrides):
    values = {
        "strategy_key": "video-smc-bos",
        "symbol": "EURUSD",
        "timeframe": "M5",
        "entry_mode": "body_break",
        "swing_left": 1,
        "swing_right": 1,
        "source_video_id": 42,
        "speaker_id": "mentor_a",
    }
    values.update(overrides)
    return LearnedStrategySpec(**values)


def _candles():
    # Pivot high at index 1 is confirmed at index 2; close at index 3 breaks it.
    return [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 9, "high": 10, "low": 8, "close": 9},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 9, "high": 12, "low": 9, "close": 11},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 11, "high": 11.5, "low": 8.5, "close": 10},
        {"timestamp": "2026-01-01T00:03:00Z", "open": 10, "high": 13, "low": 9.8, "close": 12.5},
        {"timestamp": "2026-01-01T00:04:00Z", "open": 12.5, "high": 13, "low": 10, "close": 11},
    ]


def test_body_break_signal_is_close_confirmed_and_has_valid_risk():
    signals = generate_signals_from_strategy(_candles(), _spec())
    assert len(signals) == 1
    assert signals[0]["timestamp"] == "2026-01-01T00:03:00Z"
    assert signals[0]["direction"] == "long"
    assert signals[0]["stop_price"] < 12.5 < signals[0]["target_price"]


def test_registry_uses_existing_create_version_api():
    class Registry:
        def create_version(self, **kwargs):
            return kwargs

    record = save_learned_strategy_to_registry(Registry(), _spec(), 3)
    assert record["version_number"] == 1
    assert record["evidence"]["source_video_id"] == 42
    assert record["evidence"]["generated_signals_count"] == 3


def test_bridge_runs_backtest_and_keeps_execution_disabled():
    seen = {}

    def backtest_fn(*, candles, signals):
        seen["candles"] = candles
        seen["signals"] = signals
        return {
            "trade_count": 0,
            "win_rate": 0.0,
            "profit_factor": None,
            "max_drawdown_absolute": 0.0,
            "status": "research_only",
        }

    result = run_strategy_backtest_bridge(candles=_candles(), spec=_spec(), backtest_fn=backtest_fn)
    assert seen["signals"] == result["signals"]
    assert result["backtest_result"]["status"] == "research_only"
    assert result["live_execution_enabled"] is False


def test_learning_is_blocked_without_initial_capital():
    result = run_strategy_backtest_bridge(
        candles=_candles(),
        spec=_spec(),
        backtest_fn=lambda **_: {"trade_count": 0},
        auto_self_learning_context={},
    )
    assert result["auto_self_learning"]["status"] == "blocked_missing_initial_capital"
    assert result["auto_self_learning"]["live_execution_enabled"] is False


def test_invalid_rr_and_non_monotonic_timestamps_are_rejected():
    import pytest

    with pytest.raises(ValueError, match="risk_reward_ratio"):
        generate_signals_from_strategy(_candles(), _spec(risk_reward_ratio=0))
    candles = _candles()
    candles[2] = {**candles[2], "timestamp": candles[1]["timestamp"]}
    with pytest.raises(ValueError, match="strictly increasing"):
        generate_signals_from_strategy(candles, _spec())
