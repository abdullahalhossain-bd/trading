# Time-aware historical and live video analysis

## Historical processing: current implementation milestone

The automatic historical pipeline now plans frame extraction from the probed video duration:

- Target sampling rate: 1 frame/second.
- Hard frame budget: 5,000 frames per video.
- For videos shorter than 5,000 seconds, extraction targets 1 FPS.
- For longer videos, the effective constant rate is reduced so the estimated frame count stays within the 5,000-frame budget.
- The automatic pipeline runs OCR against each extracted frame and merges OCR, visual-event and speech observations into the playback-time observation ledger.

For a 7,122-second recording, the planned rate is approximately 0.702 FPS (about one frame every 1.42 seconds), up to 5,000 frames. This is substantially denser than the previous 0.2 FPS / 500-frame automatic extraction.

The rate is a sampling compromise, not a guarantee that every intraframe change is captured. OCR and speech processing can take significant time on long recordings. The pipeline remains a historical, asynchronous batch process.

## Timestamp accuracy and market-time alignment

Extracted frame timestamps are currently estimated from the constant sampling rate and frame index. The metadata explicitly records:

- `timestamp_basis=constant_rate_playback_estimate`
- `source_pts_mapping=not_implemented`

This is not frame-accurate source presentation-timestamp (PTS) mapping, especially for variable-frame-rate media. It is also not an exchange/broker candle timestamp. Before strategy claims or timing-sensitive replay are trusted, a later stage must preserve source PTS, establish timezone and chart clock anchors, and independently align the chart to broker/market data.

## Live-video target architecture (not implemented by this milestone)

Live support must be a separate streaming ingestion path, not a reuse of the historical batch endpoint. The intended design is:

1. Ingest a timestamped stream or capture source with monotonic receive time and source presentation time.
2. Maintain a bounded rolling frame buffer; never silently drop timestamps when frames are dropped.
3. Run inexpensive frame-difference/layout checks continuously.
4. Trigger chart OCR and heavier visual analysis on material changes, while retaining periodic heartbeat observations so quiet periods are represented.
5. Transcribe audio incrementally with segment start/end timestamps.
6. Join visual, OCR and speech observations on the same media clock; keep market/exchange time as a separate, explicitly mapped clock.
7. Publish latency, dropped-frame count, queue depth and observation freshness with every live session.
8. Emit evidence-backed observations only. A detected visual change or spoken BUY/SELL phrase is not proof of an executed trade.

Initial live performance targets should be benchmarked rather than promised: capture around 1-5 FPS, lightweight visual checks around 1 FPS, and event-triggered heavier analysis. For a one-minute chart, the system must preserve sub-minute changes and candle-open/candle-close boundaries; a once-per-minute screenshot is insufficient.

## Safety and validation

- Historical and live modes are observation-only.
- Do not turn unverified OCR, speech or visual candidates directly into orders.
- Keep playback time, source PTS, wall-clock receive time and market time as distinct fields.
- Measure end-to-end latency and missed-event rates on recorded replay before enabling live alerts.
- Live ingestion, source PTS synchronization, streaming OCR and live UI delivery are future work; this document is a target design, not a claim that those capabilities are already available.
