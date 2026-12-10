# Backend and video-ingestion reliability plan

## Scope

This plan defines completion criteria for the backend/video-ingestion lifecycle only:
upload -> validation -> durable job acceptance -> processing -> recovery -> final artifacts.
It does not declare the whole Trading Intelligence Platform complete and does not enable live
trading or order execution.

## Architecture decisions

- Keep upload streaming and checksum calculation bounded in fixed-size chunks.
- Trust neither filename extension nor client-supplied MIME type. Use ffprobe against the
  stored bytes and require a real video stream with usable duration, dimensions, codec and FPS.
- Use a database-backed job/outbox as the first durable queue candidate. It avoids making a
  Redis service mandatory for local Windows development and can use the configured SQLite or
  PostgreSQL database. The worker must run as a separate process from FastAPI.
- Claim jobs atomically and use expiring worker leases/heartbeats. Delivery is at-least-once;
  every stage and artifact writer must therefore be idempotent.
- Persist stage inputs, outputs, attempt state and artifact checksums. Resume from the first
  incomplete or invalid stage, not from the beginning of every video.
- Keep the original media immutable. Derived audio, frames, transcripts and analysis outputs
  live under a per-video processing directory and are tracked in metadata/job records.

## Phases and acceptance gates

### Phase 1 — Upload and media validation

- Accept MP4, MKV and MOV (plus existing compatible formats where explicitly supported).
- Stream bytes to a temporary file, calculate SHA-256 and enforce the configured byte limit.
- Probe the actual media before creating Video/VideoSource rows.
- Reject unreadable containers, audio-only files, missing/invalid duration, missing dimensions,
  missing codec or unusable frame rate.
- Persist the normalized FFprobe result (container, duration, video codec, dimensions, FPS,
  audio streams) with the ingestion record.
- Return 413 for size overflow, 415 for unsupported extensions, 422 for invalid media and
  503 when FFprobe is unavailable. Remove partial/invalid files.

Acceptance: API tests cover MP4/MKV/MOV, corrupt bytes, unsupported extension, oversize payload,
missing FFprobe and database non-persistence on invalid media.

### Phase 2 — Durable job management

- Add a persistent processing-job table and unique idempotency key (video + pipeline version).
- Insert the job in the same DB transaction as the video record (transactional outbox).
- Atomically claim queued jobs; do not use FastAPI BackgroundTasks for critical work.
- Add a separate worker CLI/process, bounded worker concurrency, attempt count, exponential
  retry with jitter for transient failures, terminal failure for permanent media errors.
- Use lease expiry and heartbeat so another worker can reclaim a job after process death.
- Expose job ID, queued/running/retrying/completed/failed status and attempt history.

Acceptance: concurrent duplicate enqueue produces one active job; API restart does not lose
queued work; worker kill/restart reclaims expired leases; transient failure retries and permanent
failure is terminal; SQLite and PostgreSQL claim semantics are tested.

### Phase 3 — Pipeline checkpoints and idempotency

- Persist every pipeline stage as its own durable state transition.
- Key artifacts by video checksum, pipeline version, stage name and relevant settings.
- Write artifacts atomically (temporary file + fsync where supported + replace), then commit
  artifact metadata/checksum.
- Make frame, transcript, OCR, visual-event and observation-ledger writes idempotent.
- On retry, verify existing artifact checksum and inputs before reuse; invalidate downstream
  stages when an upstream input or pipeline version changes.
- Keep partial outputs and stage-specific error information for diagnosis.

Acceptance: fault injection after each stage resumes without duplicating events or corrupting
outputs; changed settings invalidate only affected downstream artifacts.

### Phase 4 — Resource and storage safety

- Enforce maximum upload size, free-disk admission threshold, per-worker memory/CPU budgets,
  FFmpeg/ffprobe timeouts, and bounded simultaneous jobs.
- Avoid unbounded frame/PTS lists for long media; stream or batch metadata where practical.
- Verify file existence, size and checksum before processing and before serving final artifacts.
- Detect and clean orphaned temporary files only after a safe age/lease threshold.
- Never delete the original source automatically; make derived-artifact cleanup explicit and
  auditable.
- Surface disk-full, missing-source and corrupted-artifact states without marking success.

Acceptance: low-disk, missing/corrupt artifact, timeout, memory-pressure and worker-saturation
tests fail safely and leave recoverable job state.

### Phase 5 — End-to-end integration and operational verification

- Run upload -> job acceptance -> worker -> all stages -> final output with real media fixtures.
- Cover MP4/MKV/MOV, silent video, audio/video, variable frame rate, large media, corrupt media,
  duplicate upload, duplicate process request, API restart and worker crash.
- Add a documented Windows local-worker workflow and production deployment guidance.
- Publish test reports and a reproducible long-video benchmark; unit tests alone are not proof
  of production reliability.

Acceptance: all deterministic CI tests pass, fault-injection tests pass, and at least one
representative long recording completes on the target Windows PC with verified output hashes.
Production sign-off additionally requires a deployment with durable database/storage and an
operator-tested backup/restore procedure.

## Reference projects and adopted patterns

- Dramatiq: separate worker processes, acknowledgement after execution, retry/backoff and
  re-delivery after worker death. Adopt idempotent task handling and bounded retries, not the
  Redis dependency by default.
  https://github.com/Bogdanp/dramatiq
- Prefect: persisted task state, retries, cache keys and result persistence. Adopt explicit
  stage identity and persisted output verification, not the full orchestration service.
  https://github.com/PrefectHQ/prefect
- FFmpeg/ffprobe: inspect container and stream metadata from the media bytes; reject files that
  cannot be opened or do not contain a video stream.
  https://ffmpeg.org/ffprobe.html
- Existing repository references remain in OPEN_SOURCE_REFERENCE_REVIEW.md. No reference code
  is copied wholesale; dependencies are added only where they materially improve reliability.

## Current status

- Phase 1 implementation is on branch feat/video-ingestion-phase1-validation (CI: 370 tests passed).
- Phase 2 implementation is on branch feat/video-ingestion-phase2-durable-jobs (CI: 379 tests passed).
- Phase 3 implementation is on branch feat/video-ingestion-phase3-stage-recovery (CI: 386 tests passed).
- Phase 4 implementation is on branch feat/video-ingestion-phase4-resource-safety (CI: 395 tests passed).
- Phase 5 implementation is on branch feat/video-ingestion-phase5-e2e-acceptance (CI: 401 passed, 0 skipped; FFmpeg/FFprobe-backed upload-to-worker E2E and corrupt-media tests ran).
- No claim of 100% backend/video-ingestion completion is made by this plan.


### Additional integration gates
- PostgreSQL 16 CI service runs the Alembic head migration and concurrent worker-claim integration test; SQLite-only tests are not treated as proof of PostgreSQL locking behavior.
- Real-media acceptance covers MP4, MKV, MOV, silent MP4, variable-frame-rate MP4, corrupt MP4, API-client restart between enqueue and worker execution, and durable final observation-ledger creation.
- CI installs FFmpeg/FFprobe explicitly; a missing binary must not silently skip these media tests in the hosted CI job.
- Production multi-host contention, actual OS-process kill/restart against a persistent deployment volume, large real-world long-form videos, and hardware-specific CPU/RAM/disk limits remain deployment acceptance tasks; CI fixtures do not prove those production properties.


### External implementation references reviewed
- FFmpeg/FFprobe — container and stream probing, machine-readable metadata, and invalid-input failure behavior: https://ffmpeg.org/ffprobe.html
- Dramatiq — idempotent background actors, bounded retries, exponential backoff, and dead-letter handling: https://dramatiq.io/guide.html
- Prefect — persisted task results, per-stage retries, run history, and resuming downstream work from successful stages: https://www.prefect.io/solutions/durable-execution

These projects are architectural references only. This repository keeps its own SQLAlchemy/Alembic-backed job and stage tables; no runtime dependency on Dramatiq or Prefect was introduced. PostgreSQL-specific locking is tested separately from SQLite unit tests.


### PostgreSQL worker contention stress gate
- The PostgreSQL integration test now starts eight independent worker sessions against eight queued jobs while the global capacity is four.
- It asserts exactly four distinct jobs are leased concurrently, exactly four worker slots and running jobs are active, then completes that wave and verifies the released slots admit the remaining four jobs exactly once.
- This is a deterministic concurrency regression test, not a substitute for multi-host soak testing or a production process-kill test.
