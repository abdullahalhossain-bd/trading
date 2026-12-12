# Video frame synchronization and chart-state tracking

## Reference review

This phase adopts narrowly scoped ideas from established projects:

- PySceneDetect (BSD-3-Clause): adaptive scene-change detection, frame-level analysis, and PTS-aware handling of variable-frame-rate media. Its documentation recommends the PyAV backend for difficult VFR files. We use FFprobe best-effort PTS in the current stack rather than introducing a new runtime dependency.
  - https://github.com/Breakthrough/PySceneDetect
  - https://www.scenedetect.com/docs/latest/
- TransNetV2 (MIT): learned shot-boundary detection. The model is not bundled into the trading pipeline because it adds model weights, inference dependencies, and compute cost; its benchmarked scene-boundary approach is a future optional adapter, not a default dependency.
  - https://github.com/soCzech/TransNetV2

Stars are only a discovery signal; they are not a substitute for evaluating accuracy on chart recordings.

## Source PTS timeline

After frame extraction, the API probes decoded source frames with FFprobe
`best_effort_timestamp_time`, then maps each constant-rate sample target to
the nearest source presentation timestamp. The sidecar is written to:

`data/videos/processed/video_<ID>/frames/frame_timeline.json`

By default, the mapping residual tolerance is half the median positive source-frame interval plus 2 ms. This is deliberately tied to source frame cadence rather than the much larger sampled-frame interval; frames outside tolerance remain review-only.

Each record stores:

- sampled frame index and filename;
- target sample time and selected source PTS;
- playback-relative timestamp in milliseconds;
- source-frame index and mapping residual;
- `mapped` or `needs_review` status.

The API exposes mapping coverage and per-frame residuals. Events and chart OCR
use the sidecar timestamp when available; otherwise they explicitly fall back
to the previous constant-rate estimate. PTS mapping establishes video playback
time only. It does not establish the market clock, broker timezone, or candle
bar-open time.

The PTS pass currently performs an additional FFprobe frame scan after
extraction. This improves traceability but costs additional decode time on long
videos. A future optimization can collect source PTS in the same FFmpeg decode
pass and retain the same sidecar contract.


## Verified market-clock anchors

Historical video-to-market mapping now has a separate reviewer-gated calibration
path. Submit at least three independent chart-clock observations to
`POST /api/v1/videos/{video_id}/market-clock-anchors` with
`X-Reviewer-Token`. Each observation binds a media playback timestamp to an
explicit timezone-aware chart timestamp and immutable source frame ID. The API
stores these as append-only `VideoEvent` records with configured reviewer
identity; clients cannot self-assert the reviewer field.

`GET /api/v1/videos/{video_id}/market-clock-calibration` returns the
multi-anchor affine clock fit, verified inlier/outlier source IDs, drift and
residual uncertainty. The calibration requires at least three verified
anchors, rejects excessive drift/residuals, and refuses to map outside the
first/last verified anchor. It does not yet auto-link every frame to MT5 bars;
that integration and real-recording validation remain separate acceptance
gates. See [VIDEO_MARKET_CLOCK_CALIBRATION.md](VIDEO_MARKET_CLOCK_CALIBRATION.md).

## Chart-state transition candidates

The OpenCV event detector now combines normalized-frame pixel difference with
phase-correlation translation. A large translation with adequate phase
response is labelled `chart_viewport_shift_candidate`; larger scene changes
remain `scene_change_candidate`. The shift is measured in normalized
thumbnail pixels, not source pixels.

These are heuristic candidates. They do not prove a chart scroll, zoom,
symbol change, timeframe change, or market event. A human or a later dedicated
chart-layout classifier must confirm the interpretation. Zoom and axis-scale
changes are not yet separately classified.

## Bounded event-aware OCR

The automatic workflow no longer OCRs every extracted frame. It selects:

- a regular coverage frame every 10 seconds;
- frames associated with visual, scene, or viewport-shift candidates;
- a deterministic maximum of 800 frames.

The selected-frame count, policy, failed-frame count and latency summary are
stored in automatic-processing metadata. This reduces repeated OCR on nearly
identical frames while preserving event candidates and broad timeline coverage.
It does not guarantee every transient chart state is captured; interval and
budget must be evaluated against labelled recordings.

## Validation

Run:

    pytest tests/test_frame_timeline.py tests/test_video_sampling.py tests/test_chart_transition_classification.py tests/test_ffmpeg_adapter.py

For a real recording, compare the sidecar against FFprobe frame timestamps,
inspect high-residual samples, verify event timestamps against the player
timeline, and label scroll/zoom/symbol/timeframe transitions. Do not use these
visual candidates as trade instructions or verified OHLC data.
