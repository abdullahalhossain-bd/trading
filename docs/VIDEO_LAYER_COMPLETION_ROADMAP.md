# Video Layer Completion Roadmap

This document is the source of truth for the staged completion of the video intelligence
layer. A feature is not production-ready merely because its module exists: it must be
integrated, tested, observable, and validated against representative real media.

## Architecture contract

A supported video URL or uploaded video must enter the same durable processing pipeline:

`URL / Upload -> Provider Validation -> Metadata + Content Identity -> Durable Job Queue
-> Download / Local Storage -> Media Probe -> Frame Timeline + Audio Extraction
-> ASR -> Transcript Analysis -> OCR + Chart Geometry + Vision
-> Audio/Visual/Market Evidence Ledger -> Zone Evidence JSON -> Human Review`.

All stages must be idempotent and checkpointed. Missing evidence, failed model calls,
unmapped timestamps, and uncertain chart calibration must remain explicit. AI-generated
interpretations are hypotheses, not ground truth and never directly authorize execution.

## Phase tracking

| Phase | Scope | Current status | Exit criteria |
|---|---|---|---|
| 0 | Architecture and reuse audit | Complete | Existing importer, queue, worker, checkpoints, ASR, vision, and ledger mapped |
| 1 | URL ingestion and orchestration | In progress | Allowlisted provider adapters, URL safety, idempotency, recovery, end-to-end tests |
| 2 | Transcript coverage and ASR quality | In progress | Every valid segment accounted for; failed chunks explicit; real WER/CER and latency benchmarks |
| 3 | Zone evidence and provenance | In progress | JSON evidence contains original frame references, SHA-256, speech context, reasoning, and review state |
| 4 | Human review and correction history | In progress | Append-only corrections, reviewer identity, before/after evidence, version history |
| 5 | Pattern knowledge registry | In progress | Versioned definitions, positive/negative examples, approvals, provenance |
| 6 | Detector factory and evaluation | In progress | Deterministic wrapper over allowlisted rules, tests, held-out evaluation, shadow mode, human activation |
| 7 | Live video and market synchronization | Not started | Capture, shared clock domain, freshness/skew gates, reconnect and soak tests |
| 8 | Production validation | Not started | Real-video benchmark suite, crash recovery, resource limits, security, monitoring, release gates |

## Current implementation notes

### Transcript analysis

Qwen transcript interpretation now uses sequential bounded chunks across all valid
transcript segments rather than selecting a small evenly spaced sample. Long segments
are split into adjacent text excerpts. Evidence quotes are still checked against the
original full segment text. The result reports submitted, successfully covered, failed,
and excluded segment indices. Partial coverage must not be represented as complete.

The setting previously named `ollama_text_max_segments` now acts as an upper bound
on excerpts per request chunk, together with `ollama_text_chunk_segments`. The
`ollama_text_max_characters` setting is a per-chunk character budget. This increases
model work for long transcripts; end-to-end latency and memory must be benchmarked
before choosing production defaults. The Qwen benchmark harness now calls the same
production interpreter rather than a separate sampled one-shot prompt. It reports full
segment/character coverage, per-chunk latency, aggregate Ollama token throughput and local
process RSS. Example:

```powershell
python scripts/benchmark_qwen_transcript.py `
  .\data\videos\processed\video_3\transcript_analysis.json `
  --model qwen3:14b --timeout 180 --chunk-segments 40 `
  --max-segments 80 --max-characters 12000 `
  --output .\reports\video_3-qwen-full-coverage.json
```

A benchmark is still required on the target Windows machine with the real transcript and
Ollama models; CI does not prove the one-hour processing-time target.

### Zone evidence

Automatic processing writes `processed/video_<id>/zone_evidence.json` next to the
observation ledger. Each zone record includes the source event, frame index, relative
frame path and SHA-256 (when the frame exists), visual reasoning, calibrated-price
candidates, nearby transcript segments, exact-quote-validated Qwen speech hypotheses,
model/provider, confidence, and explicit unverified/pending-review status. A bounded
Qwen text reconciliation stage now assesses whether speech supports, contradicts, or
only contextualizes the visual observation. It cannot create or alter zones, and any
support/contradiction decision must include exact quotes from both speech and visual
evidence. Invalid or unavailable assessments remain ambiguous and lower pipeline quality.
All fusion outputs remain research-only, not ground truth. Fusion is bounded to
8 zones per request and 32 zones per video by default; skipped/failed zones are explicitly
marked ambiguous or budget-exhausted rather than silently treated as aligned.

Read the document through `GET /api/v1/videos/{video_id}/zone-evidence`. The API
validates the storage-root boundary and document schema before returning it. Original
frame images are served through the validated
`GET /api/v1/videos/{video_id}/zone-evidence/frames/{frame_name}` endpoint.

Human decisions and corrections are appended as `zone_human_review` video events and
included as `review_history` / `latest_review` in the evidence API response. The
original AI evidence file is never overwritten. A correction is currently marked
`pending` for reanalysis; automated correction-driven model reanalysis remains future
work. The current `reviewer` value is self-declared; authentication and authorization
must be added before exposing human-review endpoints to multiple users or the public.

### Pattern registry

`src/trading_intelligence/video/pattern_registry.py` provides append-only definition
versions, positive/negative example slots, explicit exceptions, and human approval gates.
`data/pattern_knowledge/registry.json` contains an intentionally empty I-BOS draft.
Its semantics are not inferred from the standard BOS concept. The user's exact definition
and labeled examples are required before approval or detector generation.

### Detector factory foundation

`pattern_detector_runtime.py` evaluates a small allowlisted declarative rule language
and returns `match`, `no_match`, or `unknown` with explicit mismatch reason codes.
`detector_factory.py` generates a deterministic Python wrapper only for the exact
currently human-approved definition version. It does not accept model-authored Python,
execute generated source, or activate the detector. Generated modules delegate to the
safe declarative runtime. `detector_evaluator.py` reports held-out confusion matrices,
precision/recall/specificity, unknown-feature coverage, and false-positive/false-negative
evidence references. Historical/held-out evaluation, sandbox soak tests, shadow mode,
rollback, and production activation remain future gates. I-BOS currently has no rules or
approved examples, so no I-BOS detector is generated.

### URL ingestion

`POST /api/v1/videos/import` and the backward-compatible
`POST /api/v1/videos/import-youtube` route currently accept validated YouTube URLs.
Arbitrary hosts and direct media URLs remain rejected. New providers must use explicit
host allowlists and provider-specific adapters; never pass arbitrary user URLs directly
to a downloader.

## Non-negotiable validation gates

- Do not claim full transcript coverage unless every valid source segment has a successful
  analysis chunk or an explicit exclusion/failure reason.
- Do not use video playback timestamps as market timestamps without independently verified
  recording-time anchors and clock-domain conversion.
- Do not reuse a zone across frames unless symbol, timeframe, calibration signature,
  geometry, and memory confidence checks all pass.
- Do not turn a model explanation into a verified zone without independent evidence.
- Keep user corrections append-only and versioned; never overwrite original model output.
- Generated detectors must run in an isolated sandbox and pass historical/held-out
  evaluation before shadow mode or human activation.
- No detector or video interpretation may place broker orders.
- Run representative real TradingView videos and live-stream soak tests before production
  readiness is claimed.
