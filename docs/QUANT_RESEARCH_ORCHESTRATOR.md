# Quant Research Orchestrator

## Purpose

`trading_intelligence.quant_research_orchestrator.run_quant_research_orchestration`
composes existing research components into one reproducible, offline report:

1. Filters all timeframes to bars whose close is no later than the supplied
   timezone-aware `as_of_timestamp`; explicitly unclosed bars are excluded.
2. Builds multi-timeframe market-structure hypotheses and causal OHLCV features.
3. Compares caller-supplied fixed strategy variants with the existing
   conservative OHLC simulator and portfolio batch analytics.
4. Runs chronological walk-forward evaluation and block-bootstrap Monte Carlo
   on each candidate's out-of-sample trades.
5. Runs optional explicit cost scenarios, clearly labelled full-history
   sensitivity rather than out-of-sample cost validation.
6. Runs deterministic Bull/Bear evidence arbitration only when the caller
   explicitly confirms that the MT5 market-clock anchor was verified.
7. Emits descriptive candidate/debate directional alignment and a mandatory
   human-review checklist.

## Input

The JSON bundle contains:
- `candles_by_timeframe`: OHLCV arrays keyed by timeframe. Candle timestamps
  are bar-open times.
- `timeframe_seconds`: duration for every supplied timeframe.
- `execution_timeframe`: timeframe used for strategy signals and backtests.
- `as_of_timestamp`, `symbol`, and `source_id`.
- `candidates`: unique named variants, each with `signals` and optional
  `parameters`. Signals must contain timestamp, direction, stop_price and
  target_price, and must be generated causally by the caller.
- Optional `cost_scenarios`, fold count, bootstrap settings and explicit cost
  assumptions. No broker costs are guessed.

## CLI

```powershell
python -m scripts.run_quant_research --help
python -m scripts.run_quant_research data/research/btcusdm_m1_bundle.json --output data/research/btcusdm_quant_report.json
```

The optional `--market-time-verified` switch must only be supplied when the
upstream Exness/MT5 clock matcher has actually verified the anchor. It is not
a convenience override.

## Interpretation and limitations

- Strategy signals are supplied, not generated, optimized or trained here.
- Walk-forward validates fixed signals; it cannot prove their generator did not
  inspect future/test-fold data.
- The VectorBT-inspired full-history portfolio comparison is descriptive, not
  out-of-sample evidence.
- Cost sensitivity uses the full closed history and is not OOS cost validation.
- Bootstrap frequencies are diagnostics, not calibrated future probabilities.
- Bull/Bear v1 is deterministic evidence arbitration, not LLM-generated debate.
- No strategy is automatically ranked, promoted, or approved.
- No live or paper trading, broker connection, order submission, or RiskGate
  bypass is introduced. Existing fail-closed RiskGate is unchanged.
- OHLC execution is not tick-level; stop wins ambiguous stop/target bars.
  Swap, margin, partial fills, contract rules and market impact remain outside
  this foundation module.

## Safety

All outputs are marked research-only. A human must inspect data provenance,
signal causality, OOS sample size, fold consistency, realistic broker costs,
minimum lot/margin feasibility, and setup rules before any further shadow
research is considered.
