# Multi-anchor video-to-market clock calibration

## Why this phase exists

A video playback timestamp or upload timestamp is not a broker-market timestamp.
A single chart-clock anchor also cannot reveal clock drift, a wrong anchor, or a
recording timeline discontinuity. Market-time mapping must therefore use several
independently verified chart-clock observations.

## Calibration contract

`market_clock_calibration.py` fits an affine mapping from media playback
milliseconds to UTC milliseconds using verified anchors only:

`market_utc_ms = intercept_ms + slope * video_timestamp_ms`

Each anchor must contain:
- `video_timestamp_ms`: media playback time derived from source PTS;
- `market_time_utc`: explicit timezone-aware chart clock converted to UTC;
- `source_id`: immutable frame/evidence identifier;
- `verified: true`: reviewer-verified chart-clock reading.

The implementation uses a Theil-Sen median slope and median intercept to limit
the influence of one incorrect chart-clock reading. Residual outliers are
excluded and the model is refitted. Calibration is rejected when fewer than
three verified inliers remain, drift exceeds the configured parts-per-million
limit, or residual error exceeds the configured millisecond tolerance.

Mapping is allowed only inside the first/last verified anchor interval. The
module never extrapolates, infers upload time, or silently accepts an unverified
anchor. Results include drift, residual uncertainty, inlier/outlier source IDs,
and explicit verification status. Automatic video processing now reads these
reviewer-approved anchor events and annotates observation-ledger records with
UTC market time only when each record falls inside the calibrated interval. The
original playback timestamp remains unchanged; out-of-range records stay unmapped.

## Initial policy defaults

- At least 3 verified anchors.
- Maximum absolute clock drift: 2,000 ppm.
- Maximum anchor residual: 1,500 ms.
- No extrapolation outside the verified anchor span.

These are conservative engineering defaults, not universal recording guarantees.
They must be calibrated against labelled recordings from the target capture
workflow. Recordings with pauses, playback-speed changes, dropped sections, or
non-linear editing should fail the residual gate and require piecewise/manual
review rather than being forced into one global clock mapping.

## API

- `POST /api/v1/videos/{video_id}/market-clock-anchors` — reviewer-authenticated batch submission using `X-Reviewer-Token`.
- `GET /api/v1/videos/{video_id}/market-clock-calibration` — inspect anchors/calibration; optionally pass `video_timestamp_ms` to map one frame.

The anchor events are stored append-only in the existing video event ledger and participate in the processing-stage fingerprint so a new calibration causes ledger reanalysis.

## Validation

Run:

```powershell
pytest tests/test_market_clock_calibration.py tests/test_video_chart_matching.py tests/test_market_time_candle_muse_review.py -q
ruff check .
ruff format --check .
```

Synthetic tests verify arithmetic and fail-closed behavior only. Production
acceptance still requires manually verified multi-anchor annotations from real
TradingView recordings and independent comparison against broker/MT5 candle
timestamps. A calibrated clock does not verify chart OHLC, strategy correctness,
or trade execution.

## Anchor correction and revocation

A reviewer can invalidate a previously accepted source without deleting history:
`POST /api/v1/videos/{video_id}/market-clock-anchors/{source_id}/revoke`
with `X-Reviewer-Token` and a reason of at least eight characters. The API
appends a revocation event containing reviewer identity and reason. The
calibration endpoint and observation-ledger pipeline exclude revoked anchors;
the original verification event remains available for audit. Re-revocation
returns a conflict rather than creating duplicate audit events.
