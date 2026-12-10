# Chart Zone Intelligence

The automatic video pipeline runs local line-geometry detection on every extracted
frame. It records candidate line segments with normalized image coordinates,
orientation, length, sampled color, frame index, and source timestamp.

When `OPENROUTER_API_KEY` is configured, up to five deterministic frames per
five-minute chunk are eligible for semantic vision analysis. A frame is sent only
when local geometry finds at least two line candidates. This bounds remote requests;
it does not mean every frame is uploaded to OpenRouter.

The configured model defaults to `meta/muse-ember-1.1:free` and can be changed with
`OPENROUTER_ZONE_MODEL`. The key is read from the local `.env` file and must never
be committed.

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
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_ZONE_MODEL=meta/muse-ember-1.1:free
```

Restart the application after changing environment variables. The pipeline does
not need the OpenRouter key for local line geometry; without a key it still records
local frame knowledge and reports remote AI analysis as not sent.

## Persistent Zone Memory

The pipeline maintains a durable local registry at `data/videos/zone_memory/registry.json`. It stores high-confidence AI zone interpretations (confidence >= 0.80), the source model, chart context, and bounded video/frame provenance.

A memory lookup is enabled only when video metadata explicitly supplies both `symbol` and `timeframe` (at the root, `chart_calibration`, `chart_pipeline`, or `market_context` object). Reuse currently requires an exact fingerprint of the symbol, timeframe, and quantized local line geometry. A match reuses the previous zone description and skips the remote vision request. Missing instrument context, empty geometry, low-confidence results, or a geometry mismatch always falls back to normal analysis.

Progress counters include `ai_frames_reused_from_memory`, plus `zone_memory_enabled`, symbol, and timeframe. Reused frames are not counted as AI requests or as lines sent to AI.

The registry is local to this application storage directory. The current implementation serializes concurrent threads in one process and writes atomically; multi-process distributed locking and price-scale-aware matching are future hardening work. The exact geometry fingerprint is deliberately conservative, so it may miss visually equivalent charts rather than risk reusing the wrong zone.


## Live dashboard

The API serves a small live dashboard at
`GET /api/v1/videos/{video_id}/zone-dashboard`. It polls the existing progress
endpoint every two seconds and displays local frame inspections, line candidates,
lines sent/not sent to vision, AI request outcomes, detected zones, and Zone Memory
reuse. The dashboard is intentionally served by FastAPI because this repository
currently has no separate web frontend package.
