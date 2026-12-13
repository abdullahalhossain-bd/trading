# Chart Zone Intelligence

The automatic video pipeline runs local line-geometry detection on every extracted
frame. It records candidate line segments with normalized image coordinates,
orientation, length, sampled color, frame index, and source timestamp.

The default vision backend is local Ollama. Up to
`VIDEO_MUSE_REVIEW_MAX_FRAMES_PER_CHUNK` deterministic frames per multimodal chunk
(default 5) are eligible for zone interpretation; a frame is sent only when local
geometry finds at least two line candidates. This bounds inference calls and does
not upload every extracted frame.

With the default backend, `OLLAMA_VISION_MODEL=qwen3-vl:8b` interprets chart images
through `OLLAMA_BASE_URL`. Set `VIDEO_MUSE_BACKEND=openrouter` to explicitly use
`OPENROUTER_ZONE_MODEL` and `OPENROUTER_API_KEY` instead. The OpenRouter key is
read from the local `.env` file and must never be committed. The same backend,
vision model, URL, timeout, and review budget are included in pipeline fingerprints
so changing providers invalidates stale chunk checkpoints.

Each chunk writes a JSON artifact to:

`data/videos/processed/video_<id>/zone_analysis/chunk_<index>.json`

The artifact contains local geometry for every inspected frame, optional AI zone
interpretations, timestamps, uncertainty notes, and per-chunk usage counters.
AI interpretations are unverified observations, not verified market levels or
trading signals.

The dashboard progress endpoint
`GET /api/v1/videos/{video_id}/progress` exposes aggregate counters under
`pipeline.zone_analysis`, including frames inspected, line candidates, lines sent
and not sent to AI, AI requests completed/failed/skipped, and zones detected.

## Configure

Add the following to the local `.env` file:

```dotenv
VIDEO_MUSE_BACKEND=ollama
OLLAMA_BASE_URL=https://your-cloudflare-tunnel.trycloudflare.com
OLLAMA_VISION_MODEL=qwen3-vl:8b
OLLAMA_TEXT_MODEL=qwen3:14b
VIDEO_MUSE_TIMEOUT_SECONDS=45
VIDEO_MUSE_REVIEW_MAX_FRAMES_PER_CHUNK=5
```

For the optional OpenRouter path, set `VIDEO_MUSE_BACKEND=openrouter`,
`OPENROUTER_API_KEY`, `OPENROUTER_ZONE_MODEL`, and `OPENROUTER_MUSE_MODEL`.
Restart the application after changing environment variables. Ollama needs no
OpenRouter key; if the configured Ollama endpoint is unreachable, local geometry
is retained and the AI review is recorded as failed.

## Persistent Zone Memory

The pipeline maintains a durable local registry at `data/videos/zone_memory/registry.json`. It stores high-confidence AI zone interpretations (confidence >= 0.80), the source model, chart context, and bounded video/frame provenance.

A memory lookup requires explicit symbol, timeframe, and a calibrated price-axis identity. A caller-supplied `chart_calibration` object takes precedence. Otherwise, sampled chart OCR attempts an automatic right-axis calibration and stores an accepted result as `ocr_price_axis_calibration` in video metadata. The extractor only considers high-confidence numeric OCR boxes physically adjacent to the far-right image border (not arbitrary numbers inside the plot), requires at least three distinct and vertically separated prices, estimates a robust pixel-to-price mapping by pair consensus, rejects weak consensus, and verifies that retained prices are strictly monotonic with vertical position. It uses the median adjacent tick slope to set a pixel-scaled OCR tolerance; labels outside the consensus are excluded. Failed or ambiguous extraction is recorded as rejected and cannot enable memory reuse.

The pipeline fingerprints the accepted calibration id, normalized price anchors, and calibrated ROI together with symbol/timeframe. If symbol/timeframe or valid calibration evidence is absent, malformed, or changed, memory reuse is disabled and the frame follows normal analysis. The OCR calibration is still an unverified observation and requires visual review; OCR confidence is not a guarantee of correct numeric transcription.

After the calibration identity matches, reuse additionally requires a one-to-one match for every detected line segment: normalized endpoint displacement <= 0.012, angle difference <= 2.5 degrees, and relative line-length difference <= 8%. Missing/extra lines, ambiguous stored matches, invalid geometry, old registry versions, or low-confidence interpretations fail closed. A small endpoint shift may therefore reuse the prior interpretation, but a changed price scale cannot. These thresholds intentionally prefer false misses over false matches.

Progress counters include ai_frames_reused_from_memory, plus zone_memory_enabled, symbol, and timeframe. Reused frames are not counted as AI requests or as lines sent to AI.

The registry is local to this application storage directory. Writes are atomic and concurrent threads in one process are serialized. Cross-process locking remains future hardening; run a single API worker when sharing this JSON registry. This is not a guarantee that a Zone can never be wrong: calibrated axis identity and geometry reduce stale reuse risk, while all AI interpretations remain unverified observations and must not be treated as trading signals.

## Real-image validation status

An exploratory OCR check was run on seven TradingView-style chart screenshots available in the working Library (the images were not copied into this repository). Four produced a monotonic right-axis calibration and three were rejected because the right-axis evidence did not meet the acceptance gates. Three exploratory hard-negative pairs were checked across same-symbol/same-timeframe screenshots: one 15-minute pair had different accepted axis calibration identities and different line geometry; two other pairs had at least one rejected calibration. Zone Memory did not reuse the reference interpretation in any of these negative pairs (0 false reuse in 3 exploratory pairs).

This is a small screenshot sanity check, **not** a representative raw-video-frame benchmark. The screenshots include annotations/infographic overlays, and there are not yet labelled adjacent-frame pairs from one continuous TradingView recording. It does not establish a zero false-positive rate. A proper benchmark must include labelled positive pairs (same zone across nearby frames) and hard negatives (same symbol/timeframe but changed zoom, price scale, crop, drawings, or a different chart), with a held-out set and false-positive counts reported separately from recall.

### Reproducible labelled-pair benchmark

Use `scripts/benchmark_zone_memory.py` with a human-reviewed JSON manifest. Keep screenshots/frames outside Git if they are private or large. Each pair is labelled by whether the exact prior zone interpretation should be reusable:

```json
{
  "schema_version": 1,
  "pairs": [
    {
      "id": "same-zone-adjacent-001",
      "reference_frame": "frames/frame_000120.jpg",
      "candidate_frame": "frames/frame_000121.jpg",
      "symbol": "BTCUSD",
      "timeframe": "5m",
      "should_reuse": true,
      "notes": "Same chart and unchanged manual support zone."
    },
    {
      "id": "changed-scale-negative-001",
      "reference_frame": "frames/frame_000120.jpg",
      "candidate_frame": "hard_negatives/zoomed_chart.jpg",
      "symbol": "BTCUSD",
      "timeframe": "5m",
      "should_reuse": false,
      "notes": "Same symbol/timeframe but price scale and viewport changed."
    }
  ]
}
```

Run:

```powershell
python scripts/benchmark_zone_memory.py --manifest .\data\zone_memory_benchmark\manifest.json --output .\data\zone_memory_benchmark\report.json
```

The report separates TP/FP/TN/FN, false-positive rate, and reuse recall. It uses the same OCR calibration, local line detector, and Zone Memory gates as the pipeline; it does not call OpenRouter. A meaningful evaluation should include hundreds of labelled pairs, adjacent-frame positives, and deliberately difficult negatives. Never infer a zero false-positive rate from a small sample.

## Live dashboard

The API serves a small live dashboard at
`GET /api/v1/videos/{video_id}/zone-dashboard`. It polls the existing progress
endpoint every two seconds and displays local frame inspections, line candidates,
lines sent/not sent to vision, AI request outcomes, detected zones, and Zone Memory
reuse. The dashboard is intentionally served by FastAPI because this repository
currently has no separate web frontend package.


## Reference projects reviewed

The implementation borrows concepts selectively rather than importing unrelated full applications:

- [chart-info-detector](https://github.com/StephanAkkerman/chart-info-detector): detects chart symbol and last-price pill. This supports verifying symbol and visible price context independently of line geometry.
- [chart-vision-mcp](https://github.com/nessos666/chart-vision-mcp): combines OCR price labels with level/zone detection; its separation of numeric labels from geometric candidates motivates the explicit price-axis calibration gate.
- [vision-market-structure-analyzer](https://github.com/Rudra-kakade/vision-market-structure-analyzer): separates chart ROI, market-structure extraction, support/resistance zones, and trend-shift analysis.
- [Algorithmic-Support-and-Resistance](https://github.com/BatuhanUsluel/Algorithmic-Support-and-Resistance): demonstrates clustering reversal points into price levels; useful as a deterministic complementary signal, not as proof that two screenshots show the same price scale.

These projects are reference material, not runtime dependencies. Their outputs must be validated against this repository's chart formats and labelled fixtures before replacing existing pipeline behavior.

## Ollama readiness, retry and quality status

The multimodal pipeline performs one bounded `/api/tags` preflight per chunk
when the configured vision backend is Ollama. A chunk only sends its sampled
frames when both the Ollama service and the configured vision model are
available. An unavailable service or missing model is recorded as
`ai_status=deferred` with a retryable reason; it is not counted as a successful
AI analysis.

Transient Ollama request failures are retried up to
`OLLAMA_VISION_MAX_RETRIES` additional times (default: 1). The readiness probe
timeout is controlled by `OLLAMA_HEALTHCHECK_TIMEOUT_SECONDS` (default: 5).
A chunk with deferred or failed AI frames is checkpointed as `partial`, not
`completed`, while local geometry and OCR evidence are retained. This keeps
local evidence available without falsely claiming that semantic AI review
succeeded.

After starting Ollama, wait until the original video-processing job has
finished, then retry only its failed/deferred AI samples. The recovery command
reuses saved local line geometry and does not repeat frame extraction or OCR:

```powershell
ollama list
ollama pull qwen3-vl:8b
python -m trading_intelligence.video.zone_recovery --video-id 4
```

Replace `4` with the target video ID. The command updates the saved chunk
artifacts, dashboard progress, and idempotent chart-zone observation events.
If Ollama is still unavailable or the model is missing, it exits without
changing the failed/deferred frame records.

Successful high-confidence interpretations continue to use the existing
context- and geometry-verified Zone Memory. Memory reuse is never based on
symbol or timeframe alone; the calibrated price-scale signature and matching
line geometry are also required.
