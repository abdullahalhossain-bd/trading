# Historical video and speech ingestion

This milestone provides local video upload, media probing, frame sampling, audio extraction
and multilingual timestamped speech transcription. It does not infer a trading strategy or
execute trades.

## Free/open-source components

- FFmpeg/ffprobe: media probing, frame sampling and WAV audio extraction.
  Upstream: https://github.com/FFmpeg/FFmpeg
- OpenCV: optional frame decoding and basic image-quality measurements.
  Upstream: https://github.com/opencv/opencv
- faster-whisper: local inference using Whisper models with CTranslate2.
  Upstream: https://github.com/SYSTRAN/faster-whisper
- Whisper model family: multilingual speech recognition.
  Upstream: https://github.com/openai/whisper

The application calls local tools and model weights; it does not call a paid API. The first
transcription downloads the selected model from its model repository, so internet access is
needed once unless the model is already cached. Subsequent inference can run offline.

## Install on Windows

Install a free FFmpeg distribution from a trusted source, add its `bin` directory to PATH,
then open a new PowerShell window and verify:

```powershell
ffmpeg -version
ffprobe -version
```

Create/activate the project virtual environment, then install:

```powershell
pip install -e ".[dev,video,speech]"
```

The `speech` extra installs faster-whisper. Its first model run downloads model weights.
The default model is `base` and runs on CPU using INT8. Larger models may improve recognition
but require more RAM and processing time. The model size can be selected per API request.
GPU use is not enabled by default.

## Video workflow

Start the local API in PowerShell terminal 1:

```powershell
uvicorn trading_intelligence.api.main:app --reload
```

Start the durable queue worker in PowerShell terminal 2:

```powershell
python -m trading_intelligence.video.worker
```

Both processes are required for automatic URL/upload processing. The API stores the
video and enqueues a durable job; the worker claims queued jobs, executes the staged
pipeline and records progress. If the worker is offline, jobs remain queued and resume
when a worker starts. Do not rely on API process startup to run the worker implicitly.

For Windows, the same two processes can be launched in separate console windows with:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_video_stack.ps1
```

Open `http://127.0.0.1:8000/docs` and use:

1. `POST /api/v1/videos/upload` — upload an MP4/MOV/M4V/MKV/WebM file.
2. `POST /api/v1/videos/{video_id}/probe` — read duration, container and stream metadata.
3. `POST /api/v1/videos/{video_id}/extract-frames` — sample visual frames.
4. Optionally `POST /api/v1/videos/{video_id}/inspect-frames` — inspect image quality.
5. `POST /api/v1/videos/{video_id}/transcribe` — extract audio as mono 16 kHz PCM WAV,
   run local Whisper transcription and return timestamped speech segments.

The transcription endpoint accepts:
- `model_size`: `tiny`, `base` (default), `small`, `medium`, or `large-v3`.
- `language`: optional language code such as `hi` or `en`; leave empty for automatic detection.

Audio is saved under `data/videos/processed/video_<id>/audio/`. The transcript JSON is saved
beside it and its path, detected language, model and segment count are recorded in the video's
metadata and audit log. Segment start/end times are milliseconds from the start of the source
video/audio. The API returns segment text and timestamps.



## Chart text OCR (first chart-vision slice)

Install the optional Python adapter:

```powershell
pip install -e ".[dev,video,ocr,speech]"
```

Also install the free Tesseract OCR executable for Windows and add its install directory
to PATH (verify with `tesseract --version`). The Python package alone does not install
the Tesseract engine. Restart the API after installation.

For an already extracted frame, call
`POST /api/v1/videos/{video_id}/analyze-chart-frame/{frame_index}`, using a 1-based
frame index (for example, frame 2). The endpoint OCRs one frame, returns word boxes and
confidence scores, extracts conservative candidates for symbol, timeframe, visible prices,
trade labels and common indicators, then persists a `chart_ocr_observation` video event.
Its timestamp is derived from the configured constant frame-sampling FPS.

OCR output is unverified text evidence. A detected BUY/SELL/SL/TP label is not proof of an
actual order or the trader's intent. Price candidates are not assigned to entry/stop/target
roles unless the corresponding visual context can be established in a later chart-layout
and MT5 synchronization stage. The endpoint intentionally analyzes one frame per request
so long videos do not trigger an unexpectedly expensive full-video OCR run.
\n## Unified video timeline

After frame detection, request `GET /api/v1/videos/{video_id}/timeline`. This combines persisted
visual events with timestamped speech segments from the completed transcript JSON. Items are
sorted by source-relative milliseconds and retain source references: visual items include the
video-event ID; speech items include the transcript path and segment index. The response reports
speech and visual source availability separately, so a visual-only timeline is useful while a
long transcription is still running or has not started.

All speech and visual candidates remain unverified evidence. A scene transition is not proof of
a trade action, and speech recognition may mishear symbols, prices or trading terms. The timeline
does not infer BUY/SELL, merge nearby events into trades, or trigger execution. Chart interpretation
and MT5 candle/time synchronization are separate later stages.

## Data integrity and limitations

The uploaded file receives a generated storage filename and SHA-256 digest. Extracted frames
are written under `data/videos/processed/video_<id>/frames`. The current frame sampling
timestamp is derived from the requested constant sampling rate; exact source PTS mapping for
variable-frame-rate video remains a later synchronization task.

Speech transcription is evidence, not verified trading intent. Recognition can mishear numbers,
prices, symbols, accents and code-switching. Do not convert transcript text directly into orders.
A later stage must align speech with chart visuals and broker data, then mark uncertain claims
as unverified. The first API implementation is synchronous; long recordings can keep the
request open for several minutes.

The default maximum upload size is 2048 MiB. Set `MAX_VIDEO_UPLOAD_MB` to change it.
Set `VIDEO_STORAGE_DIR` to change local storage. Keep the API bound to localhost;
authentication is not yet implemented.

No OCR/chart understanding, broker connection or trade execution is included in this milestone.


## Candlestick and chart-line visual candidates (early detector)

Install OpenCV through the existing optional video extra:

```powershell
pip install -e ".[dev,video,ocr,speech]"
```

For one already extracted frame, call
`POST /api/v1/videos/{video_id}/detect-chart-structure/{frame_index}`.
The frame index is 1-based. The endpoint records colored connected-component candidates
(green/red pixels often used by candle bodies) and Hough line candidates (horizontal or
diagonal) with image-pixel coordinates. It persists a `chart_structure_observation`
event on the unified video timeline. Re-running the same frame replaces only the previous
event generated by this detector.

This is an early geometry detector, not full candlestick recognition. It now attempts
a conservative chart-region candidate using several long, near-horizontal line rows with a
shared span. A single horizontal drawing is not sufficient. If no region is detected, the
detector explicitly falls back to scanning the full frame; inspect `candle_search_scope`
before interpreting component coordinates. It still does not separate candle bodies from
wicks, classify named candle patterns, confirm support/resistance or trendlines, or convert
pixels to OHLC. Colored UI elements and overlays can create false positives. All outputs are
unverified visual candidates; market prices require chart-axis calibration and timestamp-aligned
MT5 data before validation.


## Candle body/wick geometry and OHLC market structure

The chart-structure endpoint now also returns `candle_geometry_candidates`. It estimates
dense body rows and thin upper/lower wick extensions inside green/red connected components.
This is a pixel-density heuristic; hollow candles, tiny bodies, nonstandard themes, overlays,
and compression can cause misses or false positives. Pixel coordinates are not OHLC prices.

For actual swing and HH/HL/LH/LL analysis, send closed, timestamp-ordered OHLC candles to
`POST /api/v1/market-structure/analyze`. The request accepts optional `symbol` and
`timeframe`, a `candles` array with ISO-8601 timestamps and open/high/low/close values,
`left_bars`, `right_bars`, and `equal_tolerance_price`.

A pivot is timestamped at the candle where its extreme occurred, but it is not emitted until
the configured number of right-side candles is available. The response therefore includes
both `pivot_timestamp` and `confirmation_timestamp`, plus the confirmation bar index.
This avoids presenting a retrospectively identified pivot as if it were known in real time.
Labels are HH/LH/EH for highs and HL/LL/EL for lows. The first pivot of each type is marked
`initial_high` or `initial_low` because there is no previous same-side pivot to compare.

The OHLC endpoint validates timestamp ordering and candle price consistency. It does not
fetch MT5 data, infer BOS/CHoCH, or generate trade signals. The caller must ensure that all
candles belong to the same symbol/timeframe and are closed before analysis.


## Trading-aware speech recognition and transcript analysis

The local faster-whisper adapter supplies a trading-domain vocabulary prompt (XAUUSD/gold,
BTCUSD/Bitcoin, entry, SL, TP, break-even, market structure, common timeframes and indicators)
to improve recognition of domain terms. It disables cross-chunk text conditioning to reduce
repetition/continuation artifacts between independent five-minute chunks. When language is
not forced by the caller, each chunk is independently language-detected and its language and
probability are recorded on segments and in `chunk_languages`. This supports Hindi/English
code-switching analysis but does not guarantee perfect transcription.

For an already completed transcript, call
`POST /api/v1/videos/{video_id}/analyze-transcript`. This does not run Whisper again.
It reads the original `transcript.json`, preserves it unchanged, and writes
`transcript_analysis.json` alongside it. The analysis identifies exact matched trading
vocabulary, timestamps, numeric mentions (without guessing whether a number is entry/SL/TP),
and low-confidence segments that need human review. It does not translate or rewrite the
original transcript and does not claim that a mentioned action was executed.

For improved future recognition, rerun transcription only if needed, using the
`small` or `medium` model when local memory and processing time permit. Larger models
can improve accuracy but are slower and more memory-intensive; compare a short known excerpt
before retranscribing a full long video. The completed original transcript remains available.
