# YouTube video import and automatic processing

Import one user-provided YouTube video with:

    POST /api/v1/videos/import-youtube
    Content-Type: application/json

    {"url":"https://www.youtube.com/watch?v=VIDEO_ID"}

After the video is stored, the API queues local background processing automatically.
The response includes `video_id` and `processing_status_url`; poll that URL to read
stage progress and errors. The same video can be re-submitted to retry a failed or
incomplete processing run. An already-running or completed run is not queued again.

## Automatic stages

1. Probe media streams and duration with ffprobe.
2. Plan duration-aware frame extraction at a target of 1 FPS, capped at 5,000 frames (longer videos use a proportionally lower constant rate), then map sampled frames to FFprobe source presentation timestamps.
3. Extract audio and transcribe locally with faster-whisper.
4. Analyze timestamped transcript terminology.
5. Detect visual-change, scene-change and chart-viewport-shift candidates.
6. Run bounded event-aware chart OCR (10-second coverage plus event frames, maximum 800 selected frames).
7. Persist a unified playback-time observation ledger.

## Frame extraction reliability

After extraction, a frame_timeline.json sidecar stores source best-effort PTS, playback-relative time, source-frame index and mapping residual. Events and OCR use this timestamp when the sidecar is available. This is video playback time, not broker market time. The additional ffprobe frame scan has a decode-time cost on long recordings.

Frame extraction runs in bounded chunks (up to 300 output frames per FFmpeg process),
with a 180-second timeout per chunk. Completed chunks are retained in the numbered
frame directory. If a later chunk times out, retrying the video resumes after the last
contiguous completed frame instead of deleting and re-extracting earlier frames.
A gap in the numbered sequence is treated as an incomplete tail; orphaned files after
the first gap are removed before resuming. Chunk-level progress is written to the
application log.

Install FFmpeg/ffprobe and the optional dependencies:

    pip install -e ".[youtube,video,ocr,speech]"

Tesseract must also be installed and available on PATH.

## Status and retry

- `GET /api/v1/videos/{video_id}/processing` returns progress, completed stages,
  errors and observation-ledger metadata.
- `POST /api/v1/videos/{video_id}/process` queues or retries processing.

## Important limitations

The worker uses FastAPI in-process background tasks. It is suitable for the current
single-machine local workflow, but it is not a durable external queue: a process restart
can interrupt an active run. A supervised persistent worker/queue is a later reliability
milestone.

Completion currently means that the local media stages and observation ledger finished.
The final state is `completed_needs_review`, not verified. Market date/timezone mapping,
MT5 historical candle matching, trade verification and validated strategy learning are
not implemented by this worker. Speech/OCR observations remain unverified evidence.
Only import videos you have permission to download and store; no DRM or access-control
bypass is performed.
