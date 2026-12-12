"""Bridge learned video strategy hypotheses to OHLC research backtests.

Signals are timestamped at the candle close where the condition becomes known.
The research backtester enters no earlier than the next candle open. This module
never changes executable BOS/CHoCH detection and never enables live execution.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, Literal

from trading_intelligence.learning.auto_self_learning import (
    BacktestSummary,
    LearnedRuleRecord,
    run_auto_self_learning_step,
)
from trading_intelligence.research_backtest import run_ohlc_research_backtest


@dataclass(frozen=True)
class LearnedStrategySpec:
    strategy_key: str
    symbol: str
    timeframe: str
    entry_mode: Literal["wick_sweep", "body_break"]
    risk_reward_ratio: float = 2.0
    stop_buffer: float = 0.0
    swing_left: int = 2
    swing_right: int = 2
    source_video_id: int = 1
    speaker_id: str = "unknown_speaker"
    evidence: dict[str, Any] | None = None
    version_number: int = 1


def _positive_number(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    number = float(value)
    if not isfinite(number) or (number < 0 if allow_zero else number <= 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return number


def _validate_spec(spec: LearnedStrategySpec) -> None:
    for name in ("strategy_key", "symbol", "timeframe", "speaker_id"):
        value = getattr(spec, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if spec.entry_mode not in {"wick_sweep", "body_break"}:
        raise ValueError("entry_mode must be wick_sweep or body_break")
    _positive_number(spec.risk_reward_ratio, "risk_reward_ratio")
    _positive_number(spec.stop_buffer, "stop_buffer", allow_zero=True)
    for name in ("swing_left", "swing_right", "source_video_id", "version_number"):
        value = getattr(spec, name)
        if type(value) is not int or value < (0 if name in {"swing_left", "swing_right"} else 1):
            raise ValueError(f"{name} has an invalid value")
    if spec.swing_left < 1 or spec.swing_right < 1:
        raise ValueError("swing_left and swing_right must be at least 1")


def generate_signals_from_strategy(
    candles: list[dict[str, Any]],
    spec: LearnedStrategySpec,
) -> list[dict[str, Any]]:
    """Generate close-confirmed, causal OHLC signals with explicit stop/target."""
    _validate_spec(spec)
    if not isinstance(candles, list):
        raise ValueError("candles must be a list")
    if len(candles) < spec.swing_left + spec.swing_right + 2:
        return []

    normalized: list[dict[str, Any]] = []
    previous_timestamp: str | None = None
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise ValueError(f"candles[{index}] must be an object")
        timestamp = candle.get("timestamp")
        if not isinstance(timestamp, str) or not timestamp.strip():
            raise ValueError(f"candles[{index}].timestamp must be a non-empty ISO-8601 string")
        # The backtest performs strict timezone and chronological validation.
        prices = {
            field: _positive_number(candle.get(field), f"candles[{index}].{field}")
            for field in ("open", "high", "low", "close")
        }
        if prices["high"] < max(prices["open"], prices["low"], prices["close"]):
            raise ValueError(f"candles[{index}] has inconsistent OHLC")
        if prices["low"] > min(prices["open"], prices["high"], prices["close"]):
            raise ValueError(f"candles[{index}] has inconsistent OHLC")
        if previous_timestamp is not None and timestamp <= previous_timestamp:
            raise ValueError("candle timestamps must be strictly increasing")
        previous_timestamp = timestamp
        normalized.append({"timestamp": timestamp, **prices})

    left, right = spec.swing_left, spec.swing_right
    confirmed_highs: dict[int, float] = {}
    confirmed_lows: dict[int, float] = {}
    for pivot_index in range(left, len(normalized) - right):
        window = normalized[pivot_index - left : pivot_index + right + 1]
        pivot_high = normalized[pivot_index]["high"]
        pivot_low = normalized[pivot_index]["low"]
        if pivot_high == max(row["high"] for row in window):
            confirmed_highs[pivot_index + right] = pivot_high
        if pivot_low == min(row["low"] for row in window):
            confirmed_lows[pivot_index + right] = pivot_low

    active_high: float | None = None
    active_low: float | None = None
    signals: list[dict[str, Any]] = []
    rr = float(spec.risk_reward_ratio)
    buffer = float(spec.stop_buffer)

    for index, candle in enumerate(normalized):
        # A pivot becomes usable only at the close of its right-confirmation bar.
        if index in confirmed_highs:
            active_high = confirmed_highs[index]
        if index in confirmed_lows:
            active_low = confirmed_lows[index]

        high, low, close = candle["high"], candle["low"], candle["close"]
        signal: dict[str, Any] | None = None
        if spec.entry_mode == "wick_sweep":
            if active_low is not None and low < active_low and close >= active_low:
                stop = low - buffer
                risk = close - stop
                if risk > 0:
                    signal = {
                        "timestamp": candle["timestamp"],
                        "direction": "long",
                        "stop_price": round(stop, 8),
                        "target_price": round(close + risk * rr, 8),
                    }
                    active_low = None
            elif active_high is not None and high > active_high and close <= active_high:
                stop = high + buffer
                risk = stop - close
                if risk > 0:
                    signal = {
                        "timestamp": candle["timestamp"],
                        "direction": "short",
                        "stop_price": round(stop, 8),
                        "target_price": round(close - risk * rr, 8),
                    }
                    active_high = None
        else:
            if active_high is not None and active_low is not None and close > active_high:
                stop = active_low - buffer
                risk = close - stop
                if risk > 0:
                    signal = {
                        "timestamp": candle["timestamp"],
                        "direction": "long",
                        "stop_price": round(stop, 8),
                        "target_price": round(close + risk * rr, 8),
                    }
                    active_high = None
            elif active_low is not None and active_high is not None and close < active_low:
                stop = active_high + buffer
                risk = stop - close
                if risk > 0:
                    signal = {
                        "timestamp": candle["timestamp"],
                        "direction": "short",
                        "stop_price": round(stop, 8),
                        "target_price": round(close - risk * rr, 8),
                    }
                    active_low = None

        if signal is not None:
            signals.append(signal)
    return signals


def save_learned_strategy_to_registry(
    registry: Any,
    spec: LearnedStrategySpec,
    signals_count: int,
) -> Any:
    """Save an immutable strategy version using the repository registry API."""
    _validate_spec(spec)
    if type(signals_count) is not int or signals_count < 0:
        raise ValueError("signals_count must be a non-negative integer")
    rules = {
        "entry_mode": spec.entry_mode,
        "risk_reward_ratio": spec.risk_reward_ratio,
        "stop_buffer": spec.stop_buffer,
        "swing_left": spec.swing_left,
        "swing_right": spec.swing_right,
    }
    evidence = {
        "source_video_id": spec.source_video_id,
        "speaker_id": spec.speaker_id,
        "generated_signals_count": signals_count,
        **(spec.evidence or {}),
    }
    # The current StrategyRegistry exposes create_version(), not register_version().
    if hasattr(registry, "register_version"):
        return registry.register_version(
            strategy_key=spec.strategy_key,
            symbol=spec.symbol,
            timeframe=spec.timeframe,
            rules=rules,
            evidence=evidence,
        )
    if hasattr(registry, "create_version"):
        return registry.create_version(
            strategy_key=spec.strategy_key,
            version_number=spec.version_number,
            symbol=spec.symbol,
            timeframe=spec.timeframe,
            rules=rules,
            evidence=evidence,
        )
    raise TypeError("registry must expose register_version() or create_version()")


def run_strategy_backtest_bridge(
    *,
    candles: list[dict[str, Any]],
    spec: LearnedStrategySpec,
    backtest_fn: Callable[..., dict[str, Any]] | None = None,
    registry: Any | None = None,
    auto_self_learning_context: dict[str, Any] | None = None,
    initial_capital: float | None = None,
) -> dict[str, Any]:
    """Generate signals, optionally register a version, backtest, then learn safely.

    Auto self-learning is invoked only when a context and positive initial_capital
    are supplied. Absolute backtest drawdown is normalized by that capital before
    it is passed to the learner's fractional max_drawdown threshold.
    """
    signals = generate_signals_from_strategy(candles, spec)
    registry_record = (
        save_learned_strategy_to_registry(registry, spec, len(signals))
        if registry is not None
        else None
    )
    runner = backtest_fn or run_ohlc_research_backtest
    backtest_result = runner(candles=candles, signals=signals)
    if not isinstance(backtest_result, dict):
        raise TypeError("backtest_fn must return a dictionary")

    result: dict[str, Any] = {
        "strategy": asdict(spec),
        "signals_generated": len(signals),
        "signals": signals,
        "registry_record": registry_record,
        "backtest_result": backtest_result,
        "live_execution_enabled": False,
    }

    if auto_self_learning_context is not None:
        if initial_capital is None:
            result["auto_self_learning"] = {
                "status": "blocked_missing_initial_capital",
                "live_execution_enabled": False,
            }
        else:
            capital = _positive_number(initial_capital, "initial_capital")
            required = {
                "video_id",
                "speaker_id",
                "candidate_rules",
                "reconciliation_correct",
                "reconciliation_total",
                "existing_knowledge",
            }
            missing = required.difference(auto_self_learning_context)
            if missing:
                raise ValueError(f"auto_self_learning_context missing: {sorted(missing)}")
            profit_factor = backtest_result.get("profit_factor")
            summary = BacktestSummary(
                total_trades=int(backtest_result.get("trade_count", 0)),
                win_rate=float(backtest_result.get("win_rate", 0.0)),
                profit_factor=float(profit_factor) if profit_factor is not None else 0.0,
                max_drawdown=float(backtest_result.get("max_drawdown_absolute", 0.0)) / capital,
            )
            existing = auto_self_learning_context["existing_knowledge"]
            if not isinstance(existing, dict) or any(
                not isinstance(item, LearnedRuleRecord) for item in existing.values()
            ):
                raise TypeError("existing_knowledge values must be LearnedRuleRecord instances")
            report, updated = run_auto_self_learning_step(
                video_id=int(auto_self_learning_context["video_id"]),
                speaker_id=str(auto_self_learning_context["speaker_id"]),
                candidate_rules=auto_self_learning_context["candidate_rules"],
                reconciliation_correct=int(auto_self_learning_context["reconciliation_correct"]),
                reconciliation_total=int(auto_self_learning_context["reconciliation_total"]),
                backtest=summary,
                existing_knowledge=existing,
            )
            result["auto_self_learning"] = {
                "report": asdict(report),
                "knowledge": {key: asdict(value) for key, value in updated.items()},
                "live_execution_enabled": False,
            }
    return result
