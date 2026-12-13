# Automatic video URL ingestion

The API accepts public HTTPS YouTube video links and places source downloads on a durable PostgreSQL/SQLite-backed queue. A separate worker downloads and validates the media, stores the original, then transactionally queues the existing video-analysis pipeline.

## Install the optional downloader

```powershell
pip install -e '.[youtube]'
```

## Apply database migrations

```powershell
alembic upgrade head
```

## Start the workers

Run the YouTube source-download worker and the existing video-processing worker as separate long-running processes/services:

```powershell
python -m trading_intelligence.video.youtube_download_worker
python -m trading_intelligence.video.worker
```

The YouTube worker claims durable download jobs, renews a 15-minute lease while downloading, and retries transient failures with bounded exponential backoff. The video worker handles the analysis job created after a download is validated and stored.

Both workers and the API must use the same database and the same persistent `VIDEO_STORAGE_DIR`. For multi-host deployment, that storage path must be a shared persistent volume accessible to the API and both workers; a container-local filesystem is not sufficient.

## Submit a video URL

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/videos/from-url `
  -H "Content-Type: application/json" `
  -d '{"url":"https://www.youtube.com/watch?v=VIDEO_ID"}'
```

The API validates and canonicalizes the URL, creates or reuses one durable download job, and returns HTTP 202 with `download_job_id` immediately. It does not invoke yt-dlp or download media in the API request.

Poll the returned status URL, or call:

```powershell
curl.exe http://127.0.0.1:8000/api/v1/videos/youtube-imports/JOB_ID
```

When the download worker finishes, the response includes the stored `video_id`, the queued `processing_job`, and a `processing_status_url`. A queued download is not a completed analysis: the video-processing worker must also finish, and the evidence/status should be reviewed.

## Idempotency and recovery

- Equivalent YouTube watch, short, live-replay, embed, and youtu.be URLs canonicalize to one source URL.
- A unique database constraint prevents duplicate download jobs for the same canonical URL.
- Repeated API requests reuse queued/running jobs. Failed jobs can be requeued by submitting the same URL again.
- Worker leases allow another worker to recover a job after a process exits unexpectedly.
- The video row and its downstream processing job are committed together. If a worker crashes after that commit but before marking the download job complete, its retry detects the existing source/video and completes without downloading again.
- A queued download job and a queued video-processing job are separate lifecycle stages.

## Current boundaries

- Only supported HTTPS YouTube domains are accepted; arbitrary URLs are rejected.
- Playlists and active live streams are not imported. Import the replay after the stream ends.
- The optional yt-dlp dependency must be installed in the download-worker environment.
- FFmpeg/FFprobe must be installed in the download-worker environment for media validation.
- The downloader does not bypass DRM, sign-in restrictions, or private-video access controls. Only import media you have permission to store.
- Market-structure labels remain evidence-backed candidates. Speaker-specific terms must be learned from source videos and must not be treated as universal definitions.

## Local upload alternative

For a local media file, `POST /api/v1/videos/upload` validates, stores, and queues the same automatic analysis pipeline.
