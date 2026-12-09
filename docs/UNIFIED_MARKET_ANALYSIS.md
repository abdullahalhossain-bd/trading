# Unified OHLC Market Analysis

## API

`POST /api/v1/market-analysis/analyze`

Accepts one ordered series of 5–10,000 closed OHLC candles, with optional symbol and timeframe metadata and the same detector parameters used by the standalone market-structure API.

## Included evidence

The response combines the existing confirmed-pivot market-structure analyzer and the rule-based candlestick detector:

- Confirmed swing highs/lows and HH/HL/LH/LL labels
- Close-based BOS and CHoCH
- Three-candle fair-value-gap candidates and as-of-last-candle mitigation state
- Last-opposing-candle order-block candidates
- Equal-high/low liquidity pools and wick-through/rejection sweeps
- Prior-only ATR displacement candidates
- Sweep → displacement → structure-break inducement sequence candidates
- Candlestick pattern candidates
- A unified timestamped evidence timeline and summary counts

The complete standalone detector outputs are retained under `market_structure` and `candlestick_patterns`; the unified timeline is an index for navigation, not a replacement for their detailed records.

## Causality and provenance

- All detectors consume the same supplied OHLC sequence; source is labelled `supplied_ohlc`.
- No detector uses future candles to classify its event. A swing pivot is inserted into the timeline at its confirmation index/time, not at the earlier candle where the extreme occurred.
- The timeline is sorted by candle index. Events on the same candle are ordered by event type for deterministic output.
- Mitigation, invalidation, pool sweep and similar lifecycle statuses are evaluated over the full supplied history and are explicitly as-of-last-candle values. They must not be backdated as knowledge available at formation.
- Chart OCR and OpenCV screenshot geometry are excluded. Image-derived observations are not silently promoted into verified OHLC data.

## Interpretation limits

This is an evidence aggregation layer, not a strategy, probability model or trade-signal generator. The response status is `analysis_only_no_trade_signal`. All observations remain `ohlc_derived_unverified` and require validation against correctly sourced market data, instrument/timeframe-specific methodology and out-of-sample backtests. No entry, exit, position sizing or execution instruction is produced.


## Timestamp handling

ISO-8601 timestamps are compared as UTC instants. Timestamps with an explicit UTC offset are converted to UTC for ordering checks; timestamps without an offset are interpreted as UTC. Original timestamp strings are preserved in the analysis output.
