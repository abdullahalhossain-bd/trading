# OHLC Candlestick Pattern Recognition

## Reference repositories

- [xgboosted/pandas-ta-classic](https://github.com/xgboosted/pandas-ta-classic) — MIT; 62 native Python CDL pattern implementations. Used as the primary reference for pattern coverage and OHLC-first implementation choices.
- [TA-Lib/ta-lib-python](https://github.com/TA-Lib/ta-lib-python) — BSD-2-Clause; widely used candlestick pattern catalogue and an optional future parity oracle.

The project intentionally does not add either package as a runtime dependency. The detector is pure Python and consumes the platform's normalized OHLC candle schema, avoiding dependency/version coupling and keeping local installation lightweight.

## API

`POST /api/v1/candlestick-patterns/analyze`

Request fields: optional `symbol`, optional `timeframe`, and 1–10,000 timestamp-ordered OHLC candles.

The first release detects doji variants, spinning tops, marubozu, hammer-family candidates with simple preceding-close context, engulfing, harami, piercing line, dark cloud cover, morning/evening star, three white soldiers, three black crows, inside bars and outside bars.

Each result includes its candle index/timestamp, direction, body ratio, human-readable rule, and explicit `ohlc_pattern_candidate` / `ohlc_derived_unverified` status. Multiple patterns may be reported on one candle.

## Interpretation and limitations

- This is deterministic pattern geometry, not a probability model, trading signal, entry instruction or profitability claim.
- Candlestick names are convention-dependent. Thresholds are transparent heuristics and are not claimed to match every TA-Lib or pandas-ta-classic edge case.
- Hammer/shooting-star family labels use three strictly rising/falling prior closes as a minimal context heuristic; trend strength, support/resistance, volatility regime and market session are not yet evaluated.
- Morning/evening star rules do not require price gaps, because continuous FX/CFD markets often do not gap between candles.
- OHLC inputs must be real market candles with correct symbol, timeframe and timezone alignment. Chart-image-derived partial OHLC must not be treated as verified market data.
- No future candle is used to classify a pattern. Results are candidates and require later strategy-level validation/backtesting.

## Future work

Add parity tests against pandas-ta-classic/TA-Lib on shared fixtures, then evaluate pattern outcomes separately by instrument and timeframe using walk-forward testing.
