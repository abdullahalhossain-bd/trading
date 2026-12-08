# Confirmed OHLC Structure Breaks

The market-structure analyzer now emits close-based Break of Structure (BOS) and
Change of Character (CHoCH) events from confirmed fractal pivots.

## Causality rules

- A swing level is eligible only at or after its `confirmed_at_index`.
- A bullish break requires a candle close strictly above the latest confirmed swing high.
- A bearish break requires a candle close strictly below the latest confirmed swing low.
- The first directional break is labelled BOS; a break in the opposite direction is
  labelled CHoCH; a later break in the same direction is BOS.
- A broken pivot is consumed once and cannot emit repeated events.
- Wick-only sweeps do not count as BOS/CHoCH in this version.

Each event includes the break candle timestamp, broken level, source pivot timestamp,
pivot confirmation timestamp, confirmation delay and break basis.

## Important limitations

These are deterministic OHLC-derived observations, not trade signals. The BOS/CHoCH
classification is a deliberately simple trend-state model and should be validated against
the platform's chosen trading methodology before strategy use. If both sides are swept
inside one candle but the close remains between the levels, no event is emitted. Inputs
must be closed candles from one symbol and timeframe, ordered by timestamp.

The implementation is inspired by public ICT/SMC indicator concepts but is independently
implemented to preserve the platform's no-look-ahead confirmation semantics.
