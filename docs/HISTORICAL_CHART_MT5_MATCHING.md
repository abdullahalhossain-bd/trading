# Historical chart-to-MT5 matching foundation

This phase introduces deterministic primitives, not automatic OHLC extraction from arbitrary
chart frames.

- Calibrate a linear price axis from at least two explicit pixel/price anchors.
- Map video playback time to UTC only after an explicit timezone-aware market-time anchor.
- Compare reconstructed chart OHLC candidates with MT5 candles at exact UTC timestamps.
- Require a caller-specified price tolerance and preserve per-field errors.
- Never choose a nearest timestamp or infer a missing market date.

The matcher returns `verified` only when every supplied candidate has an exact timestamp
and all four OHLC values are within tolerance. Otherwise it returns `needs_review`.

The next implementation step is to produce chart-candle candidates from detected candle
body/wick pixels, chart crop geometry, and price-axis calibration, then fetch the exact
historical range through the existing MT5 adapter. No candidate is considered verified
until those independent stages provide provenance.
