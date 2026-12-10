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

## Reliability boundary

The current worker uses FastAPI in-process background tasks. It is not a durable
queue and active work can be interrupted by process restart. It is suitable for
the local single-process workflow, not multi-worker production processing.
A persistent queue/worker and cross-process job lease are required before
claiming restart-safe automation.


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
