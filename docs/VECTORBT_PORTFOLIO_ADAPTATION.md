# VectorBT-inspired portfolio research

This project adopts selected portfolio research ideas from VectorBT without
adding VectorBT as a runtime dependency or copying its source code.

## Added module

`trading_intelligence.vectorbt_inspired_portfolio.run_portfolio_batch`

It compares multiple named strategy variants against one shared OHLC timeline.
Each variant is an independent portfolio column with its own initial cash and
precomputed signals. Per-variant parameter metadata and trading-cost overrides
are retained in the comparison output.

For each variant it returns:
- trade records from the existing conservative OHLC simulator;
- a realized-PnL equity curve aligned to candle timestamps;
- total return, ending equity, maximum drawdown and drawdown duration;
- period volatility, and optionally annualized return/volatility, Sharpe,
  Sortino and Calmar ratios;
- close-to-close buy-and-hold benchmark return and excess return;
- a compact comparison row suitable for parameter/strategy review.

## Execution and causality

The existing `run_ohlc_research_backtest` remains authoritative:
- signals observed at a candle close enter no earlier than the next candle open;
- if stop and target are both touched in one OHLC bar, stop wins;
- spread, slippage and commission remain explicit assumptions.

This batch layer does not generate signals or optimize parameters. The caller
must create each variant's signal list using training data only, then pass
those variants for out-of-sample comparison. Supply `periods_per_year` only
when its value matches the input candle timeframe (for example, 525600 for
continuous 1-minute bars, before accounting for market closures).

## Deliberate limitations

This is not VectorBT's vectorized NumPy/Numba engine. It is a dependency-light
batch adapter that provides labeled strategy columns and comparable portfolio
analytics while preserving this repository's existing fill semantics.

Each strategy has independent cash; there is no shared cash, cross-asset
allocation, dynamic position sizing, compounding, cash/margin rejection,
intrabar tick matching, or unrealized mark-to-market. The equity curve reflects
realized trade PnL only. Annualized ratios are omitted unless explicitly
configured. No parameter optimizer, broker connection, paper trading, or live
execution is introduced. Existing RiskGate remains unchanged.

## Upstream concepts

- VectorBT portfolio simulation and broadcasting:
  https://vectorbt.dev/api/portfolio/base/
- VectorBT returns statistics:
  https://vectorbt.dev/api/portfolio/base/
- VectorBT order and trade records:
  https://vectorbt.dev/api/portfolio/orders/
  https://vectorbt.dev/api/portfolio/trades/

No VectorBT source code is copied.
