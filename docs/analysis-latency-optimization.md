# Analysis Latency Optimization (Phase 1.5)

## Why this phase exists

Historical video processing and live market analysis have different workloads, but both need measurable latency and reliable event handling. The current video pipeline is stage-sequential; transcription accumulates all chunk segments before writing the transcript, and chart OCR iterates over frames serially. Stage-only progress also hides work inside long stages.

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

## Initial implementation delivered

- Added dependency-free nearest-rank percentile and duration-summary helpers.
- Pipeline metadata now records per-stage start/end timestamps and elapsed milliseconds when a stage completes or fails.
- Pipeline metadata records total wall-clock processing time.
- Chart OCR records per-frame latency sample count, mean, P50, P95, maximum, requested/processed/failed frame counts.
- Added unit tests for empty samples, nearest-rank percentiles, invalid percentile bounds, and duration summaries.

These metrics are persisted under `automatic_processing.stage_metrics`, `automatic_processing.total_processing_ms`, and `automatic_processing.ocr_frame_latency`. They become complete as stages finish; a currently running stage exposes its start time but not a final duration yet.

## Delivery sequence

1. Baseline instrumentation and benchmark fixture.
2. Incremental transcription checkpoints and resume.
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

- [ ] Stage, chunk, and frame timings are persisted and queryable.
- [ ] Queue wait is separated from processing time.
- [ ] Transcription saves completed chunks atomically and resumes safely.
- [ ] OCR worker count is configurable and bounded.
- [ ] Output ordering and source timestamps remain deterministic.
- [ ] Replay speed changes wall-clock playback only, never event timestamps.
- [ ] Baseline/optimized benchmark reports wall time, throughput, P50/P95, memory, and failures.
- [ ] Existing lint, formatting, and tests pass.
