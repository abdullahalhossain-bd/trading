# Automatic video URL ingestion

The API accepts public HTTPS YouTube video links and routes the downloaded media through the same validated upload path as local files.

## Install the optional downloader

```powershell
pip install -e '.[youtube]'
```

## Start the worker once

Keep the durable video worker running in a separate terminal/service:

```powershell
python -m trading_intelligence.video.worker
```

This is a one-time service requirement, not a per-video step. The API queues the work; the worker claims jobs, renews leases, checkpoints stages, and retries eligible failures.

## Submit a video URL

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/videos/from-url `
  -H "Content-Type: application/json" `
  -d '{"url":"https://www.youtube.com/watch?v=VIDEO_ID"}'
```

The endpoint downloads one video (playlists are disabled), validates the resulting media with FFprobe, stores the original with a SHA-256 identity, and transactionally queues the existing durable video-processing job. The worker then runs the configured video pipeline; use `GET /api/v1/videos/{video_id}/progress` to inspect progress and `GET /api/v1/videos/{video_id}/zone-evidence` for the evidence bundle when available.

## Current boundaries

- Only `youtube.com` subdomains and `youtu.be` are accepted. Other hosts are rejected rather than fetched as arbitrary URLs.
- URL download occurs during the API request, so long videos can exceed reverse-proxy/request timeouts. For production-scale ingestion, move the download itself into a dedicated durable source-download worker and return a job ID immediately.
- The downloader is optional. Install the `youtube` extra before enabling this endpoint.
- A queued job is not a completed analysis. The worker must be running, required optional media/ASR/OCR/MT5 dependencies must be configured, and progress/evidence must be checked.
- Market-structure labels remain evidence-backed candidates. Speaker-specific terms (including I-BOS) must be learned from the source video and must not be treated as universal definitions.

## Upload alternative

For a local media file, `POST /api/v1/videos/upload` already validates, deduplicates, stores, and queues the same automatic pipeline.
## Human zone corrections and durable reanalysis

A reviewer submits a correction through
`POST /api/v1/videos/{video_id}/zone-evidence/{zone_id}/review` using the configured
`X-Reviewer-Token`. A corrected decision now creates a separate durable processing job
in the same database transaction as the immutable review event and audit record.

- The reanalysis job has a versioned pipeline identity and a SHA-256 fingerprint over
  the source evidence, zone, review version, and correction payload. Repeated enqueue
  operations for that identity are idempotent.
- The worker reruns the pipeline under the new version, bypassing the completed-video
  short circuit while keeping the original AI observation and source frame evidence.
- The regenerated zone evidence carries the latest correction in a separate
  `human_correction` provenance object. AI coordinates and confidence are not silently
  overwritten; the corrected result remains pending a fresh human approval.
- The zone-evidence response resolves each review's live reanalysis state from its
  durable job (`queued`, `running`, `completed`, or `failed`).
- The exact pre-reanalysis JSON snapshot is retrievable at
  `GET /api/v1/videos/{video_id}/zone-evidence/versions/{evidence_sha256}`; the
  SHA-256 path segment is verified before the snapshot is returned.

This is a provenance-preserving reanalysis workflow, not automatic acceptance of a
reviewer's corrected price values. A human must inspect the regenerated evidence and
approve it separately.
