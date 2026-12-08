# Confirmed OHLC Market Structure and Fair Value Gaps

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


## Three-candle fair-value gaps

The analyzer also reports wick-to-wick three-candle fair-value-gap (FVG) candidates:

- Bullish: the third candle's low is above the first candle's high, and the middle candle closes bullish.
- Bearish: the third candle's high is below the first candle's low, and the middle candle closes bearish.
- The gap is confirmed only when the third candle is included as a closed candle.
- `min_fvg_gap_price` optionally filters gaps smaller than a caller-supplied absolute price distance.
- Later supplied candles are checked for first overlap and full traversal of the gap. Status is explicitly reported as of the last supplied candle.

FVGs are OHLC-derived observations, not proof of institutional orders, market inefficiency,
support/resistance, or a trade setup. The absolute minimum-gap threshold is instrument- and
price-scale-dependent. The analyzer does not infer volume, order flow, or whether a gap will
act as support/resistance. A backtest must avoid treating the final mitigation status as known
at the original formation timestamp.


## Order-block candidates

For each unambiguous BOS/CHoCH event, the analyzer searches backward from the break candle
to (but not including) the break candle, starting after the source pivot, and selects the
nearest opposing-colour candle:

- Bullish candidate: last bearish candle before the bullish structure break.
- Bearish candidate: last bullish candle before the bearish structure break.
- The candidate zone is the full high-low range of that source candle.
- Subsequent candles determine first touch, full traversal, or close-based invalidation.
- The output records the source break and origin candle timestamps and reports status as
  of the final supplied candle.

This is a deliberately simple, reproducible order-block heuristic. It does not establish
institutional participation, displacement quality, volume imbalance, premium/discount,
or whether the zone is tradable. If no opposing candle exists between the pivot and break,
no block is emitted. Do not use final mitigation/invalidation state as information available
at the original break timestamp.


## Equal-high/low liquidity pools and sweeps

The analyzer groups confirmed same-side swing pivots into candidate liquidity pools
when their prices are within `equal_tolerance_price` of the running cluster mean:

- At least two confirmed swing highs form a buy-side liquidity (BSL) pool.
- At least two confirmed swing lows form a sell-side liquidity (SSL) pool.
- A pool becomes eligible only after every pivot in that cluster is confirmed.
- `liquidity_sweep_buffer_price` optionally requires the wick to penetrate beyond the
  pool level by an additional absolute price distance.
- A BSL sweep requires the candle high to exceed the pool level plus the buffer and
  the candle close to finish strictly below the pool level.
- An SSL sweep requires the candle low to fall below the pool level minus the buffer
  and the candle close to finish strictly above the pool level.

Outputs include pool pivot references, confirmation time, sweep count, first sweep,
wick extreme and rejection close. These are OHLC-derived candidate observations only:
they do not prove resting stop orders, participant intent, a reversal, or a valid entry.
The tolerance and buffer are absolute price units and must be calibrated separately
for each instrument/timeframe. Final pool/sweep status is only known as of the final
supplied candle.


## Displacement candle candidates

Displacement is measured against a prior-only Average True Range (ATR), so the current
candle is never included in its own baseline:

- The candle's high-low range must be at least `displacement_atr_multiplier × ATR`.
- The absolute body/range ratio must meet `displacement_min_body_ratio`.
- The close must be near the directional extreme, using
  `displacement_close_location_threshold`.
- Bullish and bearish candidates are emitted separately with ATR, range multiple,
  body ratio and close-location strength.
- The first `displacement_atr_period` candles are warm-up and cannot be classified.

These thresholds are configurable and instrument/timeframe dependent. This is a candle
geometry heuristic, not proof of institutional order flow, volume expansion, or intent.

## Inducement sequence candidates

An inducement candidate is emitted only when the supplied history contains this ordered
sequence within `inducement_max_bars`:

1. A confirmed buy-side or sell-side liquidity wick-through/rejection sweep.
2. A displacement candle in the opposite direction after the sweep.
3. A same-direction BOS or CHoCH close break at or after that displacement candle.

For example, a buy-side sweep followed by bearish displacement and a bearish structure
break is labelled a bearish inducement-side candidate. The inverse sequence is bullish.
The output links the source pool, sweep, displacement and structure-break timestamps.

This is an explicit, testable sequence heuristic—not proof that a trader was induced,
that stops were intentionally targeted, or that a reversal will continue. No sequence
is emitted when the displacement is absent or occurs before the sweep.
