# Live stream processing architecture and safety boundary

## Current implementation status

The repository has an offline YouTube replay pipeline. It is not yet a real-time
stream recorder or a continuously running live-analysis service. The importer
rejects active/upcoming YouTube broadcasts rather than treating an indefinite
stream download as a completed video. Replay import is available after a stream
has ended.

A reusable fail-closed synchronization assessment is implemented in
`trading_intelligence.video.live_sync`. It requires audio, video, and market
timestamps to be normalized to the same UTC epoch or monotonic session clock.
It rejects missing modalities, future timestamps, stale feeds, and excessive
cross-modality skew. This primitive is not yet wired to a live recorder,
orchestrator, strategy engine, or broker execution adapter.

## Required runtime architecture

1. **Stream capture**: ingest a supported stream protocol into bounded rolling
   audio/video segments; persist segment sequence, source PTS, UTC receive time,
   and checksums.
2. **Independent workers**: ASR, frame sampling/vision/OCR, and broker market
   feed processing run concurrently with bounded queues and backpressure.
3. **Clock normalization**: retain source PTS and map it to a session clock;
   never compare media-relative timestamps directly with broker wall-clock time.
4. **Event-time fusion**: use watermarks and a bounded late-event window. A
   delayed worker must not cause old evidence to be treated as current.
5. **Evidence/strategy layer**: only evaluate a strategy when required evidence
   is complete, provenance is known, and the synchronization assessment is ready.
6. **Risk gate**: reject stale market data, missing modality, excessive skew,
   conflicting evidence, low-confidence OCR/ASR, and unknown broker session state.
7. **Execution isolation**: initially emit paper signals only. A separate
   broker adapter must enforce idempotency, position/risk limits, kill switch,
   and explicit operator enablement before any live order can be considered.

## Initial synchronization defaults

- Maximum age of the oldest modality: 2,000 ms.
- Maximum audio/video/market timestamp spread: 750 ms.
- Missing, future, or invalid timestamps: always fail closed.

These are conservative starting defaults, not validated trading thresholds.
They must be calibrated using the target stream, broker feed, machine, and
network. The caller must provide timestamps from a common clock domain.

## Acceptance criteria before live trading

- A real stream can be captured continuously without unbounded memory/disk use.
- Audio, video, and MT5 feeds have measured P50/P95/P99 latency and clock skew.
- Queue saturation, dropped segments, worker crash/restart, network interruption,
  and delayed market ticks are covered by fault-injection tests.
- Every signal links to the exact transcript segments, frame IDs, candle IDs,
  strategy version, and risk decision that produced it.
- Stale or contradictory evidence produces a no-trade result.
- Paper trading passes a long-duration soak test and broker-specific risk checks.
- Live execution remains disabled until all gates are reviewed and explicitly
  enabled by the operator.
