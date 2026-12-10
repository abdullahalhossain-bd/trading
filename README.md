# Trading Intelligence Platform

A new, clean-room project for an evidence-first, multimodal trading intelligence system.

## Initial scope

Phase 1 establishes the software foundation only:
- application configuration and structured logging
- FastAPI health endpoint
- database connection foundation
- independent risk-gate interface (safe default: deny execution)
- test and quality tooling

Supported markets include XAUUSD, BTCUSD, USOIL and broker-available Forex pairs.

## API and governance

The local API includes CRUD-style registration and retrieval endpoints for traders, video
sources, videos, evidence, strategies and append-only strategy versions. Important writes
append a SHA-256 hash-linked audit event in the same database transaction.

- API docs: http://127.0.0.1:8000/docs
- API prefix: /api/v1
- Run alembic upgrade head before using data endpoints.
- The API has no authentication and is intended for local development only. Keep it bound to
  127.0.0.1; do not expose it to the public internet.

See [docs/FREE_ONLY_POLICY.md](docs/FREE_ONLY_POLICY.md) for the mandatory no-paid-services policy.

## Free-only requirement

The project must not require paid APIs, subscriptions, hosted AI services or paid cloud
infrastructure. Prefer local processing and free/open-source components.

## Safety status

This scaffold does **not** place trades. Live execution is intentionally absent. No strategy
signal can reach a broker until data validation, risk governance, demo validation and explicit
deployment approvals are implemented and tested.

## Requirements and setup (Windows PowerShell)

- Python 3.11 or newer
- FFmpeg and ffprobe available on PATH

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -e ".[dev,video,speech,youtube]"
    Copy-Item .env.example .env
    alembic upgrade head

## Run the API

    uvicorn trading_intelligence.api.main:app --reload

Open http://127.0.0.1:8000/health and Swagger at http://127.0.0.1:8000/docs.

## Video and speech intelligence

A local video can be uploaded using POST /api/v1/videos/upload. A user-provided YouTube
video URL can be imported using POST /api/v1/videos/import-youtube with JSON
{"url":"https://www.youtube.com/watch?v=VIDEO_ID"}. The YouTube importer uses optional
yt-dlp locally, rejects non-YouTube hosts and playlists, stores a generated local filename,
records a SHA-256 checksum, and is idempotent by YouTube video ID.

After import, use the returned video_id with:
- POST /api/v1/videos/{id}/probe to inspect media streams and duration.
- POST /api/v1/videos/{id}/extract-frames to sample visual frames.
- POST /api/v1/videos/{id}/transcribe to run local multilingual faster-whisper.
- POST /api/v1/videos/{id}/analyze-transcript to extract timestamped trading terminology.
- GET /api/v1/videos/{id}/timeline to combine transcript and persisted visual events.

The YouTube importer automatically queues local processing after a successful import. Poll the returned `processing_status_url` for progress. The worker probes media, extracts frames/audio, transcribes speech, detects visual changes, runs chart OCR and writes an observation ledger. See [docs/YOUTUBE_IMPORT.md](docs/YOUTUBE_IMPORT.md) for details and limitations.

The YouTube importer does not bypass DRM, sign-in restrictions or private-video access controls.
Only import videos you have permission to download and store. YouTube availability and download
compatibility can change independently of this project. Keep the API bound to localhost.

See [docs/VIDEO_INGESTION.md](docs/VIDEO_INGESTION.md) and
[docs/YOUTUBE_IMPORT.md](docs/YOUTUBE_IMPORT.md) for workflow details and limitations.

## Tests and checks

    pytest
    ruff check .
    ruff format --check .

## Detector-only TradingView frame evaluation

To review horizontal chart structures on frames that have **already been extracted**, run:

```powershell
python scripts/evaluate_zone_candidates.py `
  --frames-dir ".\data\videos\processed\video_3\frames" `
  --output ".\artifacts\video_3_zone_review.json"
```

If frames are stored in nested folders, add `--recursive`. The evaluator scans supported image files in deterministic order and writes per-frame candidates, probable gridlines, probable overlays, errors, and aggregate counts to JSON.

This is a detector-only path: it does not invoke OCR, speech recognition, video decoding, database writes, transcript updates, or the ingestion pipeline. It can be run against a small manually reviewed TradingView screenshot set as well as an extracted frame directory.

**Interpretation and safety:** the output is an unverified computer-vision review queue, not ground truth. It does not label support/resistance/supply/demand, assign calibrated prices, or permit zone reuse. Validate precision/recall against manually annotated frames before changing thresholds or enabling any downstream reuse.


### Optional transcript-aware frame review

The detector-only evaluator can attach timestamp-aligned speech evidence to each
frame. Supply the ASR `transcript.json` and a small JSON mapping from each frame
filename to its source-video timestamp in milliseconds:

```powershell
python scripts/evaluate_zone_candidates.py `
  --frames-dir ".\\zone_review_frames" `
  --output ".\\artifacts\\zone_review_with_transcript.json" `
  --transcript-json ".\\data\\videos\\processed\\video_3\\audio\\transcript.json" `
  --frame-times-json ".\\artifacts\\frame_times_ms.json"
```

Example `frame_times_ms.json`:

```json
{
  "frame_000071.jpg": 101000,
  "frame_000134.jpg": 190000,
  "frame_000174.jpg": 248000
}
```

The timestamps above are illustrative only; use actual source-video timestamps.
The evaluator matches ASR segments within a configurable 15-second window and
preserves the matched text as evidence. It emits separate discussion cues for
possible wick sweeps, liquidity sweeps, wick/Fibonacci percentage measurements,
and Fibonacci levels. Speech context never confirms what a chart line represents,
changes CV candidate status, or enables zone reuse. The frame timestamp mapping
is explicit so filename frame numbers are never mistaken for seconds or FPS.
