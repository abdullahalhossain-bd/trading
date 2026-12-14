"""Offline Quant Research Orchestrator.

Composes closed-bar multi-timeframe research, fixed-signal portfolio comparison,
walk-forward OOS validation, block-bootstrap stress, explicit cost scenarios,
and verified-MT5 Bull/Bear evidence into one auditable report.

This orchestrator does not generate signals, tune parameters, or execute orders.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from trading_intelligence.learning.verified_market_debate import run_verified_mt5_debate
from trading_intelligence.research_backtest import (
    BacktestInputError,
    evaluate_cost_sensitivity,
)
from trading_intelligence.research_robustness import (
    RobustnessInputError,
    evaluate_strategy_robustness,
)
from trading_intelligence.strategy_research_pipeline import build_strategy_research_package
from trading_intelligence.vectorbt_inspired_portfolio import (
    PortfolioBatchError,
    run_portfolio_batch,
)


class QuantResearchOrchestrationError(ValueError):
    """Invalid top-level research orchestration input."""


def _utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise QuantResearchOrchestrationError(f"{field} must be a timezone-aware ISO-8601 string.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise QuantResearchOrchestrationError(f"{field} must be ISO-8601.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise QuantResearchOrchestrationError(f"{field} must include a timezone.")
    return parsed.astimezone(UTC)


def _closed_candles(
    candles: Any,
    *,
    timeframe: str,
    seconds: int,
    as_of: datetime,
) -> tuple[list[dict[str, Any]], int]:
    if not isinstance(candles, list):
        raise QuantResearchOrchestrationError(f"candles_by_timeframe[{timeframe}] must be a list.")
    if type(seconds) is not int or seconds <= 0:
        raise QuantResearchOrchestrationError(f"timeframe_seconds[{timeframe}] must be positive.")
    closed = []
    excluded = 0
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise QuantResearchOrchestrationError(f"{timeframe}[{index}] must be an object.")
        opened = _utc(candle.get("timestamp"), f"{timeframe}[{index}].timestamp")
        explicit_closed = candle.get("is_closed")
        if explicit_closed is False or opened + timedelta(seconds=seconds) > as_of:
            excluded += 1
            continue
        closed.append(candle)
    closed.sort(key=lambda row: _utc(row["timestamp"], f"{timeframe}.timestamp"))
    stamps = [_utc(row["timestamp"], f"{timeframe}.timestamp") for row in closed]
    if any(right <= left for left, right in zip(stamps, stamps[1:], strict=False)):
        raise QuantResearchOrchestrationError(
            f"{timeframe} candle timestamps must be unique and strictly increasing."
        )
    return closed, excluded


def _validate_candidate(candidate: Any, index: int) -> dict[str, Any]:
    if not isinstance(candidate, dict):
        raise QuantResearchOrchestrationError(f"candidates[{index}] must be an object.")
    name = candidate.get("name")
    if not isinstance(name, str) or not name.strip():
        raise QuantResearchOrchestrationError(f"candidates[{index}].name must be non-empty.")
    signals = candidate.get("signals")
    if not isinstance(signals, list):
        raise QuantResearchOrchestrationError(f"candidates[{index}].signals must be a list.")
    parameters = candidate.get("parameters", {})
    if not isinstance(parameters, dict):
        raise QuantResearchOrchestrationError(f"candidates[{index}].parameters must be an object.")
    if len(signals) > 50000:
        raise QuantResearchOrchestrationError(f"candidates[{index}] exceeds 50000 signals.")
    return {"name": name, "signals": signals, "parameters": parameters}


def _alignment(signals: list[dict[str, Any]], debate: dict[str, Any]) -> dict[str, Any]:
    decision = debate.get("debate", {}).get("judge", {}).get("decision")
    expected = {"BULLISH_EDGE": "long", "BEARISH_EDGE": "short"}.get(decision)
    counts = {"long": 0, "short": 0, "other": 0}
    for signal in signals:
        direction = signal.get("direction") if isinstance(signal, dict) else None
        if direction in {"long", "short"}:
            counts[direction] += 1
        else:
            counts["other"] += 1
    directional_total = counts["long"] + counts["short"]
    aligned = counts.get(expected, 0) if expected else 0
    return {
        "market_research_direction": decision,
        "candidate_signal_counts": counts,
        "alignment_ratio": aligned / directional_total if expected and directional_total else None,
        "interpretation": (
            "descriptive_alignment_only_not_a_trade_filter"
            if expected else "no_verified_directional_market_edge"
        ),
    }


def run_quant_research_orchestration(
    candles_by_timeframe: dict[str, list[dict[str, Any]]],
    *,
    timeframe_seconds: dict[str, int],
    execution_timeframe: str,
    as_of_timestamp: str,
    symbol: str,
    source_id: str,
    candidates: list[dict[str, Any]],
    market_time_verified: bool = False,
    cost_scenarios: list[dict[str, Any]] | None = None,
    folds: int = 3,
    quantity: float = 1.0,
    spread_bps: float = 0.0,
    slippage_bps: float = 0.0,
    commission_bps: float = 0.0,
    bootstrap_runs: int = 1000,
    block_size: int = 1,
    seed: int = 42,
    minimum_oos_trades: int = 30,
    include_feature_rows: bool = False,
    max_candidates: int = 32,
    max_candles: int = 200000,
) -> dict[str, Any]:
    """Run one reproducible research report for fixed, caller-supplied candidates.

    Candle timestamps are bar-open timestamps. Only bars whose close is at or
    before as_of_timestamp and which are not explicitly marked is_closed=False
    are eligible. Candidate signals must already be causally generated by the
    caller; the orchestrator cannot prove their training/test provenance.
    """
    as_of = _utc(as_of_timestamp, "as_of_timestamp")
    if not isinstance(symbol, str) or not symbol.strip():
        raise QuantResearchOrchestrationError("symbol must be non-empty.")
    if not isinstance(source_id, str) or not source_id.strip():
        raise QuantResearchOrchestrationError("source_id must be non-empty.")
    if type(market_time_verified) is not bool:
        raise QuantResearchOrchestrationError("market_time_verified must be a boolean.")
    if not isinstance(candles_by_timeframe, dict) or not candles_by_timeframe:
        raise QuantResearchOrchestrationError(
            "candles_by_timeframe must be a non-empty object."
        )
    if (
        not isinstance(timeframe_seconds, dict)
        or set(candles_by_timeframe) != set(timeframe_seconds)
    ):
        raise QuantResearchOrchestrationError(
            "timeframe_seconds must define exactly the supplied candle timeframes."
        )
    if execution_timeframe not in candles_by_timeframe:
        raise QuantResearchOrchestrationError(
            "execution_timeframe is not present in candle data."
        )
    if not isinstance(candidates, list) or not candidates:
        raise QuantResearchOrchestrationError("candidates must be a non-empty list.")
    if type(folds) is not int or not 2 <= folds <= 10:
        raise QuantResearchOrchestrationError("folds must be an integer between 2 and 10.")
    if type(max_candidates) is not int or not 1 <= max_candidates <= 32:
        raise QuantResearchOrchestrationError("max_candidates must be between 1 and 32.")
    if len(candidates) > max_candidates:
        raise QuantResearchOrchestrationError(f"candidates cannot exceed {max_candidates}.")
    if type(max_candles) is not int or max_candles < 10:
        raise QuantResearchOrchestrationError("max_candles must be an integer >= 10.")

    normalized_candidates = [
        _validate_candidate(candidate, index) for index, candidate in enumerate(candidates)
    ]
    names = [item["name"] for item in normalized_candidates]
    if len(names) != len(set(names)):
        raise QuantResearchOrchestrationError("Candidate names must be unique.")

    closed_by_timeframe: dict[str, list[dict[str, Any]]] = {}
    excluded_counts = {}
    for timeframe, rows in candles_by_timeframe.items():
        closed, excluded = _closed_candles(
            rows,
            timeframe=timeframe,
            seconds=timeframe_seconds[timeframe],
            as_of=as_of,
        )
        if len(closed) > max_candles:
            raise QuantResearchOrchestrationError(
                f"{timeframe} has {len(closed)} closed candles; limit is {max_candles}."
            )
        closed_by_timeframe[timeframe] = closed
        excluded_counts[timeframe] = excluded

    execution_candles = closed_by_timeframe[execution_timeframe]
    if len(execution_candles) < max(8, (folds + 1) * 2):
        raise QuantResearchOrchestrationError(
            "Not enough closed execution-timeframe candles for the requested research folds."
        )

    try:
        context = build_strategy_research_package(
            closed_by_timeframe,
            timeframe_seconds=timeframe_seconds,
            as_of_timestamp=as_of.isoformat(),
            symbol=symbol,
            source_id=source_id,
            include_feature_rows=include_feature_rows,
        )
    except (TypeError, ValueError, KeyError) as exc:
        raise QuantResearchOrchestrationError(f"Market-context research failed: {exc}") from exc

    portfolio_candidates = [
        {**candidate, "quantity": quantity}
        for candidate in normalized_candidates
    ]
    try:
        portfolio = run_portfolio_batch(
            execution_candles,
            portfolio_candidates,
            initial_cash=1000.0,
            spread_bps=spread_bps,
            slippage_bps=slippage_bps,
            commission_bps=commission_bps,
            max_strategies=max_candidates,
        )
    except (BacktestInputError, PortfolioBatchError, TypeError, ValueError) as exc:
        raise QuantResearchOrchestrationError(f"Portfolio comparison failed: {exc}") from exc

    robustness_reports = []
    cost_reports = []
    for candidate in normalized_candidates:
        try:
            robustness = evaluate_strategy_robustness(
                execution_candles,
                [candidate],
                folds=folds,
                quantity=quantity,
                spread_bps=spread_bps,
                slippage_bps=slippage_bps,
                commission_bps=commission_bps,
                bootstrap_runs=bootstrap_runs,
                block_size=block_size,
                seed=seed,
                minimum_oos_trades=minimum_oos_trades,
                max_candidates=1,
            )
            robustness_reports.append({
                "name": candidate["name"],
                "status": "completed",
                "report": robustness["candidates"][0],
                "data_fingerprint_sha256": robustness["data_fingerprint_sha256"],
            })
        except (BacktestInputError, RobustnessInputError, TypeError, ValueError) as exc:
            robustness_reports.append({
                "name": candidate["name"],
                "status": "blocked",
                "reason": str(exc),
            })

        if cost_scenarios:
            try:
                sensitivity = evaluate_cost_sensitivity(
                    execution_candles,
                    candidate["signals"],
                    scenarios=cost_scenarios,
                    quantity=quantity,
                )
                cost_reports.append({
                    "name": candidate["name"],
                    "status": "completed_full_history_sensitivity",
                    "report": sensitivity,
                    "interpretation": (
                        "Descriptive full-history sensitivity only; not an out-of-sample cost test."
                    ),
                })
            except (BacktestInputError, TypeError, ValueError) as exc:
                cost_reports.append({
                    "name": candidate["name"],
                    "status": "blocked",
                    "reason": str(exc),
                })
        else:
            cost_reports.append({
                "name": candidate["name"],
                "status": "not_run",
                "reason": "Supply explicit cost_scenarios; no broker costs are assumed.",
            })

    if market_time_verified:
        try:
            debate = run_verified_mt5_debate(
                execution_candles,
                symbol=symbol,
                timeframe=execution_timeframe,
                market_time_verified=True,
            )
        except (TypeError, ValueError, KeyError) as exc:
            debate = {
                "status": "blocked_invalid_verified_market_data",
                "reason": str(exc),
                "safety": {"live_execution_enabled": False},
            }
    else:
        debate = {
            "status": "blocked_unverified_market_time",
            "reason": (
                "Bull/Bear evidence arbitration requires an upstream "
                "verified MT5 clock anchor."
            ),
            "safety": {
                "research_only": True,
                "live_execution_enabled": False,
            },
        }

    candidate_alignment = [
        {
            "name": candidate["name"],
            **_alignment(candidate["signals"], debate),
        }
        for candidate in normalized_candidates
    ]

    return {
        "schema_version": "quant_research_orchestration_v1",
        "status": "completed_research_only",
        "experiment": {
            "symbol": symbol,
            "source_id": source_id,
            "as_of_timestamp": as_of.isoformat(),
            "execution_timeframe": execution_timeframe,
            "closed_candle_counts": {
                timeframe: len(rows) for timeframe, rows in closed_by_timeframe.items()
            },
            "excluded_candle_counts": excluded_counts,
            "candidate_names": names,
        },
        "market_context": context,
        "portfolio_comparison": portfolio,
        "walk_forward_and_monte_carlo": {
            "status": "completed_with_candidate_level_results",
            "reports": robustness_reports,
            "method": "chronological_fixed_signal_oos_folds_then_block_bootstrap",
        },
        "cost_sensitivity": {
            "status": "completed" if cost_scenarios else "not_configured",
            "reports": cost_reports,
        },
        "bull_bear_market_review": debate,
        "candidate_directional_alignment": candidate_alignment,
        "human_review": {
            "required": True,
            "automatic_ranking": False,
            "automatic_promotion": False,
            "trade_proposal_inferred": False,
            "risk_gate_approval_inferred": False,
            "next_required_checks": [
                "inspect source candle provenance and verified broker clock anchor",
                "verify signal generation used training data only inside every fold",
                "inspect out-of-sample trade count and fold-by-fold results",
                "validate spread, commission, swap, slippage and minimum-lot feasibility",
                "review strategy rules and approve any further shadow research explicitly",
            ],
        },
        "safety": {
            "broker_connected": False,
            "orders_submitted_to_broker": False,
            "live_execution_enabled": False,
            "paper_execution_enabled": False,
            "execution_eligible": False,
        },
        "limitations": [
            (
                "Candidates and signals are supplied by the caller; "
                "no strategy is generated or optimized."
            ),
            (
                "Walk-forward evaluates fixed signals and cannot prove "
                "absence of signal-generation leakage."
            ),
            (
                "Portfolio comparison is full-history descriptive research, "
                "not out-of-sample evidence."
            ),
            (
                "Cost sensitivity uses the full closed history "
                "and is not an OOS cost validation."
            ),
            (
                "Monte Carlo output is a resampling diagnostic, "
                "not a forecast or probability guarantee."
            ),
            (
                "Bull/Bear review is deterministic and uses only "
                "verified MT5 OHLC structure evidence."
            ),
            (
                "The OHLC engine is not tick-level and assumes stop-first "
                "when stop and target touch in one bar."
            ),
            (
                "No margin, swap, financing, partial fills, contract "
                "specifications or broker execution are simulated."
            ),
        ],
    }
