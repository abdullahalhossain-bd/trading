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

## Current scope and next step

This phase persists per-frame line geometry and semantic zone observations. It does
not yet implement cross-video semantic deduplication or automatic reuse of a known
zone to skip future model calls. That requires a durable zone knowledge index with
symbol/timeframe/price-scale-aware matching and confidence thresholds; visual
similarity alone must not cause a false cache hit.
