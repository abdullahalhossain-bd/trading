# Video Observation Ledger

The observation ledger is the common, ordered evidence format for the video-learning pipeline.

## Inputs

- `visual_events`: output records from visual-change detection; requires `timestamp_ms`.
- `ocr_observations`: chart OCR output with a video-relative `timestamp_ms`.
- `speech_segments`: local speech recognition segments with `start_ms` and `end_ms`.
- `transcript_observations`: timestamped transcript-analysis results.

Use `trading_intelligence.video.observation_ledger.build_observation_ledger` to merge them.

## Guarantees

- Stable playback-time ordering across modalities.
- Original evidence payloads and source/frame identifiers are preserved.
- Every item is marked `unverified_observation`.
- Playback time is explicitly kept separate from market time.
- Invalid timestamps and oversized ledgers are rejected.

This is an evidence aggregation layer, not a market-time mapper or a trade verifier. The next stage must identify explicit chart time anchors, estimate a market-time mapping with uncertainty, then compare reconstructed chart evidence with broker MT5 history.
