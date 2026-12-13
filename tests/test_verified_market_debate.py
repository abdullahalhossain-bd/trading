from __future__ import annotations

import pytest

from trading_intelligence.learning.verified_market_debate import run_verified_mt5_debate


def _candles(direction: str = "up") -> list[dict]:
    rows = []
    for index in range(12):
        base = 100 + index * (1 if direction == "up" else -1)
        rows.append({
            "timestamp": f"2026-12-14T00:{index:02d}:00+00:00",
            "open": base,
            "high": base + 1,
            "low": base - 1,
            "close": base + (0.5 if direction == "up" else -0.5),
        })
    return rows


def test_verified_mt5_debate_keeps_trader_profile_out_of_market_evidence():
    result = run_verified_mt5_debate(
        _candles(),
        symbol="BTCUSDm",
        timeframe="M1",
        market_time_verified=True,
        trader_profile={"decision_profile": {"execution_style": "CONSERVATIVE"}},
    )
    assert result["status"] == "completed_needs_review"
    assert result["trader_context"]["used_as_directional_evidence"] is False
    assert result["debate"]["safety"]["live_execution_enabled"] is False
    assert result["independent_risk_gate"]["status"] == "blocked"
    assert result["independent_risk_gate"]["shadow_backtest_enabled"] is False


def test_verified_mt5_debate_blocks_unverified_clock_mapping():
    result = run_verified_mt5_debate(
        _candles(),
        symbol="BTCUSDm",
        timeframe="M1",
        market_time_verified=False,
    )
    assert result["status"] == "blocked_unverified_market_time"


def test_verified_mt5_debate_requires_timezone_aware_broker_timestamps():
    candles = _candles()
    candles[0]["timestamp"] = "2026-12-14T00:00:00"
    with pytest.raises(ValueError, match="timezone"):
        run_verified_mt5_debate(
            candles,
            symbol="BTCUSDm",
            timeframe="M1",
            market_time_verified=True,
        )
