# Research robustness and experiment fingerprints

This module adopts selected research practices from Jesse, Qlib and RD-Agent:
chronological walk-forward evaluation, Monte Carlo/bootstrap stress testing,
and reproducible experiment metadata. It does not import those projects.

## API

`trading_intelligence.research_robustness.evaluate_strategy_robustness`

Each candidate supplies a unique name, fixed signal list, and optional parameter
metadata. The module:
1. Runs the existing chronological walk-forward evaluator on each candidate.
2. Collects only the resulting out-of-sample trade records for bootstrap stress.
3. Uses circular moving-block bootstrap to estimate total-PnL, mean-trade-PnL,
   and absolute-drawdown distributions.
4. Emits SHA-256 fingerprints for the input candle dataset and each candidate.
5. Marks candidates below the configurable minimum OOS trade count as
   `insufficient_oos_trades`; it never ranks or automatically promotes them.

## Important interpretation

The existing walk-forward evaluator tests precomputed signals. It does not
train parameters separately inside each fold. The caller must ensure signal
generation and parameter selection use training history only. A fingerprint
helps identify exact inputs; it does not prove data provenance or absence of
leakage.

Bootstrap probabilities are empirical resampling frequencies, not calibrated
probabilities of future profit. Moving blocks preserve some local sequence
structure, but not changing market regimes. Drawdown output is absolute PnL,
not account-equity percentage drawdown. Use adequate out-of-sample trade counts
and inspect fold-by-fold consistency before human review.

No automatic optimization, strategy promotion, broker connection, paper trading,
or live execution is added. Existing RiskGate is untouched.

## Upstream concepts

- Jesse backtest research, Monte Carlo and rule-significance testing:
  https://docs.jesse.trade/docs/research/backtest
- Qlib experiment recorder and standardized evaluation:
  https://qlib.readthedocs.io/en/stable/component/workflow.html
- Microsoft RD-Agent iterative hypothesis/experiment/validation loop:
  https://github.com/microsoft/RD-Agent

No upstream source code is copied.
