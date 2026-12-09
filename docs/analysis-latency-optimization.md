# Analysis Latency Optimization (Phase 1.5)

## Why this phase exists

Historical video processing and live market analysis have different workloads, but both need measurable latency and reliable event handling. The video pipeline is stage-sequential; transcription and chart OCR are long-running stages that need item-level progress, safe resume, and bounded resource use.

## Two execution modes

### Historical batch mode
Optimize total time-to-insight through bounded parallel work, caching, resumable checkpoints, and smart sampling. Preserve the original media timeline regardless of processing speed.

### Live streaming mode (future)
Consume incoming market events incrementally, maintain bounded queues, and emit analysis with event-time and processing-time metadata. This is a separate runtime path; historical batch speed alone does not prove live readiness.

## Required timing model

Every stage and work item should distinguish:

- `event_time`: timestamp in the source video or market feed.
- `started_at` / `finished_at`: wall-clock processing timestamps.
- `queue_wait_ms`: time waiting before execution.
- `processing_ms`: actual processing duration.
- `source_id` / `chunk_index` / `frame_index`: traceable source identity.

Report throughput (audio-seconds per wall-clock second, frames per second), wall-clock duration, queue wait, failure/retry counts, and P50/P95 latency when sample volume is sufficient.

## Implemented

- Dependency-free nearest-rank percentile and duration-summary helpers.
- Per-stage start/end timestamps and elapsed milliseconds.
- Total pipeline wall-clock processing time.
- Per-frame chart OCR latency and requested/processed/failed frame counts.
- Incremental transcription checkpoints: each completed audio chunk is written to an atomic JSON file immediately.
- Resume skips valid completed chunks and transcribes only missing or invalid checkpoints.
- Checkpoint directories are keyed by the audio SHA-256 and transcription configuration (model, language, device, compute type, chunk duration, prompt version), preventing reuse against changed audio or settings.
- Transcript JSON is still assembled and atomically published only after every chunk is available.

Checkpoint files live under `processed/video_<id>/audio/transcription_chunks/<config-hash>/`. A retry re-extracts/splits audio, hashes the WAV, then reuses matching chunk outputs. This favors correctness over avoiding the audio hashing and FFmpeg split overhead. A checkpoint is considered complete only when its JSON is valid and contains a language, probability, and segment list.

## Delivery sequence

1. Baseline instrumentation.
2. Incremental transcription checkpoints and resume (implemented).
3. Bounded parallel frame/OCR workers with isolated DB sessions.
4. Smart frame scheduling with explicit sampling provenance.
5. Timestamp-preserving historical replay at 1x/5x/10x/50x.
6. Benchmark report and regression thresholds.

## Safety and correctness

- Do not alter source timestamps to match replay speed.
- Do not silently discard observations; record every sampling decision.
- Keep concurrency configurable and bounded to protect RAM/CPU.
- GPU acceleration remains optional; CPU fallback must work.
- No automatic trade execution is introduced.
- Historical replay is not a substitute for live-market validation.
- Preserve the 10% daily maximum-loss guardrail for future demo workflows.

## Acceptance checklist

- [x] Completed transcription chunks are persisted atomically and resumed safely.
- [ ] Stage, chunk, and frame timings are persisted and queryable.
- [ ] Queue wait is separated from processing time.
- [ ] OCR worker count is configurable and bounded.
- [ ] Output ordering and source timestamps remain deterministic.
- [ ] Replay speed changes wall-clock playback only, never event timestamps.
- [ ] Baseline/optimized benchmark reports wall time, throughput, P50/P95, memory, and failures.
- [ ] Existing lint, formatting, and tests pass.
