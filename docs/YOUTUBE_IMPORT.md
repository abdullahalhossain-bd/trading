# YouTube video import

## Purpose

The YouTube importer brings one user-supplied historical video into the existing local video
pipeline. It does not yet interpret the video as a trader would or align the chart with MT5
history. Those are subsequent reconstruction stages.

## Install

Install FFmpeg and ffprobe, then install the optional YouTube dependency:

    pip install -e ".[youtube,video,ocr,speech]"

The YouTube downloader is yt-dlp and runs locally. It is not a paid API. Keep it updated because
YouTube may change its delivery formats and access behavior.

## Import one video

Start the API on localhost:

    uvicorn trading_intelligence.api.main:app --reload

Send a single video URL:

    POST http://127.0.0.1:8000/api/v1/videos/import
    Content-Type: application/json

    {"url":"https://www.youtube.com/watch?v=VIDEO_ID"}

The shorter `/import` route is the unified URL-ingestion entry point. The legacy
`/import-youtube` route remains available and follows the exact same pipeline.
At this stage, URL ingestion intentionally supports validated YouTube video URLs
(watch, shorts, live replay, embed and youtu.be); arbitrary hosts and direct media URLs
are rejected rather than fetched, to prevent unsafe server-side URL access. Additional
providers must be added through explicit host validation and provider-specific adapters.

The endpoint:
- accepts HTTPS URLs from supported YouTube hostnames only;
- accepts watch, shorts, live, embed and youtu.be video URLs;
- disables playlist downloads;
- does not bypass DRM, sign-in restrictions or private-video access controls;
- downloads to a temporary directory, then stores the media with a generated filename;
- enforces the configured MAX_VIDEO_UPLOAD_MB size limit;
- stores YouTube metadata, source ID, SHA-256 and an audit event;
- returns the existing video record when the same YouTube ID was already imported.

Importing a video requires that you have permission to download and store it. Respect the
creator's rights and YouTube's terms. A public watch URL does not guarantee that a video is
downloadable or that its audio/video streams are available to yt-dlp.

## Continue through the existing video pipeline

Use the returned video_id:

1. POST /api/v1/videos/{video_id}/probe
2. POST /api/v1/videos/{video_id}/extract-frames (manual endpoint defaults to 0.2 FPS; the automatic pipeline plans up to 1 FPS and 5,000 frames)
3. POST /api/v1/videos/{video_id}/transcribe
4. POST /api/v1/videos/{video_id}/analyze-transcript
5. POST /api/v1/videos/{video_id}/detect-events
6. POST /api/v1/videos/{video_id}/analyze-chart-frame/{frame_index}
7. POST /api/v1/videos/{video_id}/calibrate-chart-price-axis/{frame_index}
8. GET /api/v1/videos/{video_id}/timeline
9. GET /api/v1/videos/{video_id}/trade-evidence-timeline

Optional dependencies are required for their respective stages. Tesseract OCR also requires
the Tesseract executable on PATH.

## Current limitations

YouTube import is only the source-ingestion stage. It does not:
- semantically watch or explain every chart scene like a human trader;
- infer reliable symbol, broker suffix, timeframe, chart timezone or historical market date;
- map video playback time to the market timestamp shown on the chart;
- fetch and align the corresponding historical MT5 candle range automatically;
- compare reconstructed chart candles with MT5 candles;
- verify spoken trade claims, infer actual execution, or learn a validated strategy.

The existing OCR and OpenCV outputs are heuristic, unverified observations. Transcript matches
are speech evidence, not proof of a trade. Do not use them as trade instructions. The next
milestone must build a timestamped observation ledger, market-time mapping, MT5 history
retrieval and explicit video-versus-market validation before strategy learning.


## Evidence and human review

After automatic processing reaches `completed_needs_review`, inspect the evidence bundle:

```http
GET /api/v1/videos/{video_id}/zone-evidence
```

Each zone record includes a relative original-frame reference, SHA-256, nearby trader
speech, visual reasoning, uncertainty notes, geometry/calibration context, and an
explicit review state. Open the original frame through the frame URL included in the
record, or request it directly:

```http
GET /api/v1/videos/{video_id}/zone-evidence/frames/{frame_name}
```

Append a human decision or correction without overwriting the original AI observation:

```http
POST /api/v1/videos/{video_id}/zone-evidence/{zone_id}/review
Content-Type: application/json

{
  "decision": "corrected",
  "reviewer": "local-reviewer",
  "rationale": "The marked rectangle begins before the actual base.",
  "correction": {
    "corrected_kind": "demand",
    "note": "Use the later base visible in the source frame."
  }
}
```

Allowed decisions are `approved`, `rejected`, and `corrected`. Approval requires the
original frame to exist and its SHA-256 to match the recorded evidence. Review events
are append-only database JSON records and are merged into the evidence API response.
Correction-driven model reanalysis is still pending implementation; a correction is
not silently treated as a new ground-truth label.
