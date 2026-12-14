"""Research robustness tools inspired by Jesse, Qlib and RD-Agent.

Combines chronological out-of-sample folds, block-bootstrap Monte Carlo,
and deterministic experiment fingerprints. This evaluates supplied fixed
signals; it never trains or selects parameters from a test fold.
"""
from __future__ import annotations

import hashlib
import json
import random
from math import isfinite
from typing import Any

from trading_intelligence.research_backtest import (
    BacktestInputError,
    walk_forward_research_evaluation,
)


class RobustnessInputError(ValueError):
    """Invalid robustness-analysis input."""


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RobustnessInputError(f"{field} must be numeric.")
    result = float(value)
    if not isfinite(result):
        raise RobustnessInputError(f"{field} must be finite.")
    return result


def _fingerprint(value: Any, field: str) -> str:
    try:
        encoded = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise RobustnessInputError(
            f"{field} must contain JSON-compatible finite values."
        ) from exc
    return hashlib.sha256(encoded).hexdigest()


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise RobustnessInputError("Cannot calculate a percentile from no values.")
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def bootstrap_trade_robustness(
    trades: list[dict[str, Any]],
    *,
    simulations: int = 2000,
    block_size: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Block-bootstrap realized OOS trade PnL to stress sequence uncertainty.

    Circular moving blocks preserve short-range order dependence better than
    independent shuffling. PnL is in the same units as the supplied trade
    records; drawdown is absolute PnL, not a percentage of account equity.
    """
    if not isinstance(trades, list):
        raise RobustnessInputError("trades must be a list.")
    if type(simulations) is not int or not 100 <= simulations <= 100000:
        raise RobustnessInputError("simulations must be an integer from 100 to 100000.")
    if type(seed) is not int or seed < 0:
        raise RobustnessInputError("seed must be a non-negative integer.")
    values = []
    for index, trade in enumerate(trades):
        if not isinstance(trade, dict):
            raise RobustnessInputError(f"trades[{index}] must be an object.")
        values.append(_finite(trade.get("net_pnl"), f"trades[{index}].net_pnl"))
    if not values:
        return {
            "status": "insufficient_trades",
            "trade_count": 0,
            "simulations": 0,
            "block_size": None,
            "probability_positive_total_pnl": None,
            "total_pnl_percentiles": None,
            "mean_trade_pnl_percentiles": None,
            "max_drawdown_absolute_percentiles": None,
        }
    if type(block_size) is not int or not 1 <= block_size <= len(values):
        raise RobustnessInputError("block_size must be between 1 and trade_count.")

    rng = random.Random(seed)
    total_pnls = []
    mean_pnls = []
    max_drawdowns = []
    positive_totals = 0
    sample_count = len(values)

    for _ in range(simulations):
        sample = []
        while len(sample) < sample_count:
            start = rng.randrange(sample_count)
            sample.extend(values[(start + offset) % sample_count] for offset in range(block_size))
        sample = sample[:sample_count]

        total = sum(sample)
        total_pnls.append(total)
        mean_pnls.append(total / sample_count)
        positive_totals += total > 0

        equity = 0.0
        peak = 0.0
        drawdown = 0.0
        for pnl in sample:
            equity += pnl
            peak = max(peak, equity)
            drawdown = max(drawdown, peak - equity)
        max_drawdowns.append(drawdown)

    return {
        "status": "completed",
        "trade_count": sample_count,
        "simulations": simulations,
        "block_size": block_size,
        "seed": seed,
        "probability_positive_total_pnl": positive_totals / simulations,
        "total_pnl_percentiles": {
            "p05": _percentile(total_pnls, 0.05),
            "p50": _percentile(total_pnls, 0.50),
            "p95": _percentile(total_pnls, 0.95),
        },
        "mean_trade_pnl_percentiles": {
            "p05": _percentile(mean_pnls, 0.05),
            "p50": _percentile(mean_pnls, 0.50),
            "p95": _percentile(mean_pnls, 0.95),
        },
        "max_drawdown_absolute_percentiles": {
            "p05": _percentile(max_drawdowns, 0.05),
            "p50": _percentile(max_drawdowns, 0.50),
            "p95": _percentile(max_drawdowns, 0.95),
        },
        "method": "circular_moving_block_bootstrap_of_realized_trade_pnl",
        "limitations": [
            (
                "Bootstrap assumes supplied trades are a representative "
                "sample of future trade outcomes."
            ),
            (
                "Block bootstrap only approximates dependence; "
                "it cannot model changing market regimes."
            ),
            "Absolute PnL drawdown is not account-equity percentage drawdown.",
            (
                "This analysis cannot repair data leakage "
                "in upstream signal generation."
            ),
            (
                "Use only genuinely out-of-sample trades for an "
                "out-of-sample robustness claim."
            ),
        ],
    }


def evaluate_strategy_robustness(
    candles: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    folds: int = 3,
    quantity: float = 1.0,
    spread_bps: float = 0.0,
    slippage_bps: float = 0.0,
    commission_bps: float = 0.0,
    bootstrap_runs: int = 2000,
    block_size: int = 1,
    seed: int = 42,
    minimum_oos_trades: int = 30,
    max_candidates: int = 128,
) -> dict[str, Any]:
    """Run fixed candidate signals through walk-forward and OOS bootstrap review."""
    if not isinstance(candidates, list) or not candidates:
        raise RobustnessInputError("candidates must be a non-empty list.")
    if type(max_candidates) is not int or max_candidates < 1:
        raise RobustnessInputError("max_candidates must be a positive integer.")
    if len(candidates) > max_candidates:
        raise RobustnessInputError(f"candidates cannot exceed {max_candidates}.")
    if type(minimum_oos_trades) is not int or minimum_oos_trades < 1:
        raise RobustnessInputError("minimum_oos_trades must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise RobustnessInputError("seed must be a non-negative integer.")

    try:
        data_hash = _fingerprint(candles, "candles")
    except RobustnessInputError:
        raise

    names = set()
    reports = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            raise RobustnessInputError(f"candidates[{index}] must be an object.")
        name = candidate.get("name")
        if not isinstance(name, str) or not name.strip():
            raise RobustnessInputError(f"candidates[{index}].name must be non-empty.")
        if name in names:
            raise RobustnessInputError(f"Duplicate candidate name: {name}")
        names.add(name)
        signals = candidate.get("signals")
        parameters = candidate.get("parameters", {})
        if not isinstance(signals, list):
            raise RobustnessInputError(f"candidates[{index}].signals must be a list.")
        if not isinstance(parameters, dict):
            raise RobustnessInputError(f"candidates[{index}].parameters must be an object.")

        candidate_hash = _fingerprint(
            {"name": name, "parameters": parameters, "signals": signals},
            f"candidates[{index}]",
        )
        try:
            walk_forward = walk_forward_research_evaluation(
                candles,
                signals,
                folds=folds,
                quantity=quantity,
                spread_bps=spread_bps,
                slippage_bps=slippage_bps,
                commission_bps=commission_bps,
            )
        except BacktestInputError as exc:
            raise RobustnessInputError(f"Candidate {name}: {exc}") from exc

        oos_trades = walk_forward["trades"]
        monte_carlo = bootstrap_trade_robustness(
            oos_trades,
            simulations=bootstrap_runs,
            block_size=block_size if oos_trades else 1,
            seed=seed + index,
        )
        fold_pnls = [float(fold["net_pnl"]) for fold in walk_forward["folds"]]
        profitable_folds = sum(pnl > 0 for pnl in fold_pnls)
        fold_consistency = profitable_folds / len(fold_pnls) if fold_pnls else 0.0
        enough_trades = len(oos_trades) >= minimum_oos_trades

        reports.append({
            "name": name,
            "parameters": parameters,
            "status": (
                "reviewable_research_candidate"
                if enough_trades
                else "insufficient_oos_trades"
            ),
            "oos_trade_count": len(oos_trades),
            "profitable_fold_ratio": fold_consistency,
            "profitable_fold_count": profitable_folds,
            "fold_count": len(fold_pnls),
            "median_fold_net_pnl": _percentile(fold_pnls, 0.50) if fold_pnls else None,
            "walk_forward": walk_forward,
            "monte_carlo": monte_carlo,
            "experiment_fingerprint": candidate_hash,
            "limitations": (
                [] if enough_trades else [
                    (
                        f"Requires at least {minimum_oos_trades} "
                        "out-of-sample trades before robustness review."
                    )
                ]
            ),
        })

    return {
        "schema_version": "strategy_robustness_experiment_v1",
        "status": "research_only",
        "data_fingerprint_sha256": data_hash,
        "candidate_count": len(reports),
        "configuration": {
            "folds": folds,
            "quantity": quantity,
            "spread_bps": spread_bps,
            "slippage_bps": slippage_bps,
            "commission_bps": commission_bps,
            "bootstrap_runs": bootstrap_runs,
            "block_size": block_size,
            "seed": seed,
            "minimum_oos_trades": minimum_oos_trades,
        },
        "candidates": reports,
        "promotion_policy": {
            "automatic_promotion": False,
            "execution_eligible": False,
            "requires_human_review": True,
            "note": "No candidate is ranked or promoted automatically.",
        },
        "limitations": [
            (
                "Walk-forward evaluates supplied fixed signals; "
                "it does not train or tune strategy parameters."
            ),
            (
                "The caller must generate each fold's signals using training "
                "data only; this function cannot prove that."
            ),
            (
                "Candidate comparisons across many trials increase selection "
                "bias even when each fold is chronological."
            ),
            (
                "Bootstrap statistics are descriptive robustness estimates, "
                "not guarantees or predictive probabilities."
            ),
            (
                "The OHLC backtest retains its conservative stop-first "
                "intrabar assumption and simplified costs."
            ),
        ],
        "safety": {
            "broker_connected": False,
            "orders_submitted_to_broker": False,
            "live_execution_enabled": False,
            "paper_execution_enabled": False,
            "execution_eligible": False,
        },
    }
