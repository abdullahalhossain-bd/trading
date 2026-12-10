# Video URL to analysis workflow: verified scope

## What the YouTube URL currently triggers automatically

`POST /api/v1/videos/import-youtube` downloads an eligible, user-authorized
single video, stores it, creates the database records, and queues the local
background pipeline. The pipeline then runs these stages in order:

1. ffprobe media probe
2. duration-aware frame extraction with playback PTS provenance
3. local faster-whisper transcription
4. transcript terminology analysis
5. visual/scene/viewport event detection
6. bounded event-aware chart OCR
7. timestamped observation ledger construction

The processing endpoint exposes stage progress, per-stage timing, errors, OCR
quality status, and the downstream gates. A failed stage marks the video
`processing_failed`; a successful media pass ends as `completed_needs_review`,
not as a verified trading analysis.

## Upload validation

Direct uploads are streamed to local storage in bounded 1 MiB reads while SHA-256 and
the configured byte limit are calculated. Before any Video or VideoSource database row
is created, the stored bytes are inspected with ffprobe. The validator requires a
readable container, a video stream, positive duration and dimensions, a video codec,
and a usable average or nominal frame rate. Audio is optional and is recorded separately.

The accepted upload extension allowlist includes MP4, MKV and MOV (and the existing
M4V/WebM compatibility formats). The extension and client MIME type are not treated as
proof of media validity. The normalized container, duration, video codec, dimensions,
FPS and audio stream metadata are persisted with the ingestion record. Invalid media
is removed and receives HTTP 422; unsupported extensions receive 415; size overflow
receives 413; missing FFprobe receives 503.

YouTube downloads pass through the same ffprobe-backed validation before they are
copied into permanent storage and registered. This phase does not yet make queueing
restart-durable: the next phase replaces in-process background tasks with a persistent
job/outbox and a separate worker process.

See VIDEO_INGESTION_RELIABILITY_PLAN.md for the complete five-phase acceptance plan.

## Resource and storage safety

The worker uses a database-backed slot table to enforce a global maximum number
of active video jobs across worker processes. The default is one active job.
Configure `VIDEO_JOB_MAX_CONCURRENT` between 1 and 4. The worker also restricts
its CPU affinity to the configured logical CPU set and FFmpeg frame extraction
uses a bounded thread count and timeout.

A cross-platform RSS guard monitors the worker and its child processes. If the
combined resident memory exceeds `VIDEO_JOB_MAX_RAM_MB`, it terminates the worker;
the job lease is deliberately left to expire so another worker can recover it.
This is a polling guard, not a substitute for an operating-system/container hard
memory limit. For production deployments, also set the service/container memory
and CPU quotas.

Uploads check free disk space before writing and before each streamed chunk.
YouTube downloads check the disk reserve before download starts. Processing
checks the original source SHA-256 before using it and checks the disk reserve
before starting. Missing/corrupt originals are terminal failures; temporary
disk pressure is retryable. FFmpeg extraction is bounded by
`VIDEO_FFMPEG_THREADS` and `VIDEO_FFMPEG_TIMEOUT_SECONDS`.

Storage cleanup is dry-run by default:

    python -m trading_intelligence.video.storage_maintenance --older-than-hours 24

Apply only after reviewing the report:

    python -m trading_intelligence.video.storage_maintenance --older-than-hours 24 --apply

Unreferenced original videos are reported but are not deleted unless the
operator explicitly adds `--include-unreferenced-sources`. Existing videos'
processing directories and directories belonging to jobs with an active lease
are preserved.

## Explicit downstream gates

The URL-only worker does **not** yet have enough information to run the
remaining trading layers. It records these gates as blocked/disabled rather
than silently claiming that they ran:

- chart playback time to broker market-time mapping: requires a verified chart
  date/timezone/session anchor;
- chart-to-MT5 candle reconciliation: requires matching broker history,
  symbol/feed provenance, and broker timezone/DST assumptions;
- strategy research: requires reconciled market candles and validated evidence;
- backtesting: requires explicit strategy entry/exit rules and broker cost model;
- paper trading: requires a configured demo/paper broker adapter;
- live execution: remains disabled.

The MT5 import and multi-timeframe bundle builder are available as separate
steps. Their outputs are not automatically inferred from a YouTube URL.

## Local setup

Install FFmpeg/ffprobe and optional extras:

    pip install -e ".[youtube,video,ocr,speech]"

Tesseract must be installed separately and available on PATH. Start the API:

    uvicorn trading_intelligence.api.main:app --reload

Import a video:

    POST /api/v1/videos/import-youtube
    Content-Type: application/json

    {"url":"https://www.youtube.com/watch?v=VIDEO_ID"}

Poll:

    GET /api/v1/videos/{video_id}/processing

Retry after a failure:

    POST /api/v1/videos/{video_id}/process

Only import videos you have permission to download and store. Public URLs do not
guarantee that yt-dlp can access the streams.


## Live-stream boundary

The current YouTube importer is an **offline replay importer**, not a real-time
live-stream capture service. It downloads an eligible recording first and only
then queues the media pipeline. Active live streams and upcoming broadcasts are
rejected explicitly so an unbounded live download cannot be mistaken for a
completed video-analysis job. Import the replay after the broadcast ends.

Real-time live analysis still requires a separate stream recorder/segmenter,
bounded rolling audio/video buffers, synchronized event-time processing,
late-event handling, stale-feed detection, and a durable worker queue. Until
that path has passed end-to-end latency and fault-injection tests, live trading
signals and order execution must remain disabled.

## Durable job management

Upload and YouTube ingestion now insert a durable processing-job row in the same
database transaction as the video record. Upload content is deduplicated by
SHA-256; the unique content identity on the source row closes concurrent upload
races, and repeated identical uploads reuse the original video and job. The job
has a unique video + pipeline version idempotency key, attempt count, retry
schedule and worker lease. Repeated process requests return the existing job
instead of starting a second copy.

The API no longer executes the critical pipeline through FastAPI BackgroundTasks.
Run the worker separately after applying database migrations:

    alembic upgrade head
    python -m trading_intelligence.video.worker

The worker claims jobs atomically, renews its lease while the pipeline runs, and
retries transient failures with bounded exponential backoff. A worker killed
without releasing its job leaves a lease that expires; another worker can then
claim the job. Permanent missing-source/permission errors become terminal
failures.

Each pipeline stage now has a durable checkpoint tied to its job and an input
fingerprint. Completed stages are reused only when every recorded output file
still exists and its size and SHA-256 match. A changed upstream artifact or
processing setting invalidates the corresponding downstream fingerprint.
Frame/audio/transcript/analysis/chunk/ledger outputs are recorded as artifacts;
JSON outputs use fsync-backed temporary writes and atomic replacement. Visual,
OCR and Zone events have deterministic unique idempotency keys, so replaying a
chunk updates the existing event instead of duplicating it. Multimodal chunks
also checkpoint independently, allowing a restarted job to skip chunks whose
outputs still verify.

Job state and per-stage attempts/status are available from:

    GET /api/v1/videos/{video_id}/processing
    GET /api/v1/videos/jobs/{job_id}

Useful local settings:

    VIDEO_JOB_LEASE_SECONDS=300
    VIDEO_JOB_POLL_INTERVAL_SECONDS=2
    VIDEO_JOB_MAX_ATTEMPTS=3

Start one worker process by default on resource-constrained PCs. Multiple worker
processes may be started against the same shared database, but job claiming alone
does not make every downstream pipeline artifact idempotent. Stage-level
checkpoint/output deduplication is Phase 3; until then, a lease-expiry retry may
repeat some already completed stage side effects. Use a durable shared database
and shared persistent media storage for multi-host workers. SQLite is intended
for a single local host, not network-shared multi-host deployment.


## Parallel multimodal chunk processing

After the shared frame extraction stage, the pipeline partitions the sampled frame timeline into
independent time windows (five minutes by default). Each window runs visual-change detection and
chart OCR in a bounded thread pool; the default is two concurrent chunk workers, configurable with
`VIDEO_PARALLEL_WORKERS` (1-12). The number of time chunks is independent of the worker count, so
a one-hour recording normally creates twelve chunk records without forcing twelve simultaneous
OCR jobs. Per-chunk status is persisted under `automatic_processing.chunk_progress` and exposed
through `GET /api/v1/videos/{video_id}/progress`.

Whisper continues to split audio into matching five-minute chunks and uses its own bounded worker
pool. Audio transcription and full-video frame extraction are still separate pipeline stages;
this implementation parallelizes the per-window visual detection and OCR work, not every modality
in a single shared cross-modal worker. The unified observation ledger joins outputs by source
timestamp. Chunk completion is not proof of broker-time alignment or a trade signal.
