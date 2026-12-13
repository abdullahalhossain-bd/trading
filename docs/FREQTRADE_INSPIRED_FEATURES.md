# Freqtrade-inspired causal OHLCV features

This is an independent, minimal implementation inspired by Freqtrade/FreqAI's
separation of reusable feature engineering from future targets.

Module: trading_intelligence.freqtrade_inspired_features

Features include returns, log returns, EMA distance, Wilder RSI, ATR percentage,
realized volatility, candle body/wicks/range, close location, relative volume,
lagged returns and cyclic UTC hour/weekday features.

MT5 tick_volume is accepted when volume is absent. Missing volume is flagged.
No pandas, TA-Lib, Freqtrade, scikit-learn or model dependency is introduced.

Causality safeguards:
- Timestamps must be timezone-aware ISO-8601 bar-open times.
- is_closed=False bars are excluded.
- Optional as_of_timestamp excludes bars whose close is still in the future.
- Each feature row uses only that candle and its past.
- Future-return targets are intentionally not generated in this module.

This is research input, not a signal, validated alpha, or execution instruction.
Existing market-structure and backtest modules remain authoritative.

Upstream concept reference:
https://github.com/freqtrade/freqtrade/blob/develop/docs/freqai-feature-engineering.md

No Freqtrade source code is copied.
