# Historical candle and Muse frame review

## What the pipeline does

For OCR frames whose price-axis calibration is rejected or still requires visual review, the video pipeline now:

1. Reads the frame playback timestamp and the video's explicit `recorded_at` value.
2. Falls back to a source `release_timestamp`, `published_at`, or application upload `created_at` only as a **provisional upload-time proxy**.
3. Requires the frame PTS mapping to be `mapped` before it reports exact market-time alignment.
4. Uses the configured chart symbol/timeframe and the existing MetaTrader 5 historical candle adapter to fetch OHLCV context.
5. Sends the actual frame image, OCR right-axis candidates, rejection reason, and candle context to a vision model when the frame is ambiguous. Local Ollama is the default; OpenRouter is an explicit optional backend.
6. Stores the review result inside the OCR observation payload. Candle and Muse results never overwrite OCR prices, create ground truth, authorize calibration, or permit Zone Memory reuse.

AI review calls are capped by `VIDEO_MUSE_REVIEW_MAX_FRAMES_PER_CHUNK` (default 5), sampled deterministically across OCR-selected frames. Set it to 0 to disable AI review. Candle lookup still runs for eligible frames; a candle-provider outage is recorded and does not block visual review.

## Configuration and prerequisites

- `VIDEO_MUSE_BACKEND`: `ollama` by default, or explicitly `openrouter`.
- `OLLAMA_BASE_URL`: local Ollama server URL; defaults to `http://127.0.0.1:11434`.
- `OLLAMA_VISION_MODEL`: local vision model; defaults to `qwen3-vl:8b`.
- `OPENROUTER_API_KEY` and `OPENROUTER_MUSE_MODEL`: used only when `VIDEO_MUSE_BACKEND=openrouter`.
- `OPENROUTER_ZONE_MODEL`: remains dedicated to existing zone interpretation.
- `VIDEO_MUSE_REVIEW_MAX_FRAMES_PER_CHUNK`: maximum remote Muse calls per multimodal chunk (default 5; 0 disables remote review).
- MetaTrader 5 terminal: installed, open, logged in, and connected to the broker. The optional Python `MetaTrader5` package must be installed on Windows.
- Chart symbol and timeframe: preferably set explicitly in video metadata (the existing `market_context.symbol` and `market_context.timeframe` fields). OCR fallback is accepted only when exactly one symbol and one timeframe are detected.
- Exchange timezone: set `market_context.exchange_timezone` or top-level `exchange_timezone`. UTC is used as a neutral display fallback; naive timestamps are rejected rather than assigned an assumed timezone.
- Recording start: prefer `market_context.recording_started_at` or top-level `recording_started_at` as an ISO-8601 timestamp with an explicit offset. A timezone-aware `Video.recorded_at` is also accepted. Otherwise the upload-time proxy is used only provisionally.
- Frame PTS: the frame timeline must have `mapping_status=mapped` for exact frame-to-candle time alignment. CFR-estimated or unmapped frame times remain provisional.

## Important limits

- A YouTube `upload_date` containing only a calendar date is not an exact recording time and is not used as an exact candle timestamp.
- The upload time may be hours, days, or weeks after recording. The pipeline labels this as a proxy and never calls it exact.
- MT5 symbols are broker-specific. If OCR says `BTCUSD` but the broker uses another symbol suffix, configure the exact broker symbol in video market metadata.
- A price-axis tick can legitimately be outside a candle's OHLC range. Such a result is a discrepancy cue for Muse, not proof that the tick is wrong.
- The candle containing a frame timestamp may include later high/low/close movement. Candidate comparisons use the previous fully closed candle to avoid look-ahead; the containing candle is passed to Muse as visual context only.
- Historical candles cannot identify every axis label or replace a chart's price scale. They are independent context only.
- Local Ollama/Qwen output or optional OpenRouter Muse output is an explanation, not verified ground truth. Human-reviewed annotations and measured chart anchors are still required before calibration metrics or Zone Memory reuse.

## Stored review payload

Each reviewed OCR observation can include `market_evidence_review` with:
- `market_time`: source, timezone, UTC/exchange time, and exact/provisional status.
- `historical_candle`: containing OHLCV candle, previous fully closed candle, and no-look-ahead warning, or a not-found/unavailable reason.
- `ocr_candidates_with_market_context`: unchanged OCR prices plus descriptive candle-range context.
- `muse_visual_review`: Muse explanation or skipped/failed status.
- `safety`: explicit flags that no ground truth or calibration authorization was created.
