# Trading Intelligence Platform — Master Completion Roadmap

**Audit date:** 2026-12-13  
**Repository:** `abdullahalhossain-bd/trading`  
**Default branch at audit:** `main`  
**Audit baseline:** `35d1d623bcff157ef91733e2d0f0e7392b2d13a8`

> This is an engineering roadmap and acceptance contract, not a claim that the platform is production-ready. Percentages are directional estimates. Code on an unmerged branch is not counted as integrated into `main`; CI success is not proof of real-world accuracy or performance.

## 1. Product objective and non-goals

Build a local-first, explainable trading-education intelligence platform that can:

1. ingest trading videos and preserve source provenance;
2. extract audio, produce multilingual transcripts, and sample relevant visual frames;
3. interpret chart geometry, OCR, price axes, zones and market structure;
4. synchronize video/chart events to exact broker market time;
5. retrieve matching MT5 historical market data;
6. extract evidence-linked, versioned strategy rules;
7. backtest and validate those rules without look-ahead bias;
8. present results, uncertainty and evidence in a reviewable dashboard;
9. monitor live streams with bounded latency and fail-closed behavior.

**Safety boundary:** MT5 is a historical/demo data source only during the current roadmap. No automatic live order execution is authorized. Preserve the existing 10% daily maximum-loss policy as a hard upper bound, not as a target risk level. Missing, stale, conflicting or unverified evidence must result in abstention/no-trade.

## 1.1 Current integration snapshot — 2026-12-13

**Current main:** `35d1d623bcff157ef91733e2d0f0e7392b2d13a8`  
**Main CI after the latest merge:** tests, Ruff lint and formatting passed.  
**Open pull requests at this snapshot:** only this roadmap PR (#49). All other open branches were reviewed against the current main tree and either merged or closed as already integrated, superseded, duplicated, or unsafe to reintroduce.

### Confirmed merges in this integration pass

| PR | Result | Main-branch scope |
|---|---|---|
| #80 | Merged | Trader Thinking & Decision Engine and CI stabilization |
| #17 | Merged | Real chart screenshot validation harness |
| #82 | Merged | Candlestick confirmation engine and MSS adapter |
| #10 | Merged | Hollow-candle body/wick geometry refinement |
| #83 | Merged | SMC/IDM/protected levels, MT5 reliability, evidence-gated self-learning and strategy signal bridge |
| #73 | Merged | MT5 gap recovery and tick-stream utility scripts |
| #19 | Merged | Exness demo symbol discovery for exact XAUUSDm/BTCUSDm mapping |

PR #18 and the normalized MT5 candle/tick/gap/backfill chain were already reachable from main before this integration pass. Stale PRs #20–25 were closed after commit-ancestry verification; #22's sampled-tick approach was closed as superseded by the stronger raw tick-history and session-aware gap path.

### Explicitly not considered production-accepted

- No automatic live order execution is enabled.
- The approved-definition API remains fail-closed for wick-based BOS/CHoCH definitions; that behavior needs a separate reviewed change and dedicated tests.
- ASR speed/accuracy targets still require a measured one-hour multilingual Windows benchmark on the target PC.
- Chart price-axis, candle geometry, video-to-market clock alignment and OHLC matching still require labelled real-video/MT5 acceptance results.
- Trader-thinking extraction and self-learning remain evidence-backed research features, not proof of profitability.

The older PR inventory below is retained as a **2026-12-10 historical snapshot only**. It must not be used as the current open-PR list.

## 2. Completion estimate and accounting rules

As of 2026-12-13, the main branch contains the core video-ingestion, ASR, chart-vision, market-data, trader-thinking, SMC and strategy-research foundations. Real-world end-to-end acceptance remains incomplete; do not carry forward the historical 50% estimate or claim production readiness without the acceptance evidence below.

- Main-branch integration is materially behind the combined feature-branch implementation.
- Real-world end-to-end acceptance is lower than implementation progress.
- A feature is not "done" until its code is merged, CI passes on the resulting integration head, its acceptance tests pass on representative data/hardware, and its failure/abstention behavior is documented.
- Do not increase the completion percentage merely because a PR was opened or unit tests were added.

Re-score each layer only when its acceptance gate in this document is met.

## 3. Historical GitHub work inventory (2026-12-10 snapshot)

This section describes the repository state on 2026-12-10. It is retained for historical dependency context only; all listed PR states have since changed.

### Video / reference / ASR stack

| PR | Branch / scope | Base | Snapshot / action |
|---|---|---|---|
| #41 | `feat/reference-driven-data-bundle` — reference-driven pipeline and workflow hardening | `main` | Draft; review as a foundation candidate |
| #43 | `feat/video-ingestion-phase1-validation` — upload/media validation | PR #41 branch | Draft; merge only after #41 |
| #44 | `feat/video-ingestion-phase2-durable-jobs` — durable jobs/workers | PR #43 branch | Draft; merge only after #43 |
| #45 | `feat/video-ingestion-phase3-stage-recovery` — checkpoints/idempotency | PR #44 branch | Draft; merge only after #44 |
| #46 | `feat/video-ingestion-phase4-resource-safety` — resource/storage limits | PR #45 branch | Draft; merge only after #45 |
| #47 | `feat/video-ingestion-phase5-e2e-acceptance` — E2E and duplicate prevention | PR #46 branch | Draft; latest inspected CI had 402 passed / 1 failed in PostgreSQL concurrent atomic claim test; must fix and rerun |
| #48 | `feat/audio-asr-reliability-phase1-6` — audio/ASR/live-sync reliability | PR #47 branch | Draft; reported push CI passed 422 tests, lint and formatting; still needs real Windows acceptance and parent stack |
| #42 | `feat/parallel-whisper-streaming-foundation` | PR #41 branch | Draft; compare against #48 and older ASR work before retaining; avoid duplicate parallelism implementations |
| #40 | `feat/strategy-research-phase-ready` — strategy research foundation | `main` | Draft; independent candidate; validate against real broker data before calling complete |

### Chart / MT5 / analysis latency stack

| PR | Branch / scope | Base | Snapshot / action |
|---|---|---|---|
| #10 | candle body/wick geometry refinement | `main` | Closed PR in inspected inventory; verify merged state and regression coverage |
| #17 | real chart screenshot validation harness | `main` | Closed PR in inspected inventory; verify merged state and whether dataset is representative |
| #19 | Exness demo symbol configuration | `feat/mt5-market-data-ingestion` | Closed PR; verify integration in the historical data chain |
| #20 | normalized MT5 candle persistence | `feat/mt5-market-data-ingestion` | Closed PR; parent of #21 |
| #21 | supervised Exness MT5 candle collector | PR #20 branch | Closed PR; parent of #23 and #22 |
| #22 | sampled ticks / candle gap monitor | PR #21 branch | Closed PR; compare scope with #23 before retaining both |
| #23 | raw MT5 tick persistence/deduplication | PR #21 branch | Closed PR; parent of #24 |
| #24 | session-aware gap detection/reconciliation | PR #23 branch | Closed PR; parent of #25 |
| #25 | bounded historical MT5 candle backfill | PR #24 branch | Open, non-draft; CI had a `scripts` import failure in the inspected run; fix and verify |
| #28 | historical chart-to-MT5 candle matching | `main` | Draft; formatting check was failing in inspected CI; needs calibrated real-frame validation |
| #30 | analysis latency instrumentation | PR #28 branch | Draft; integrate after #28 |
| #31 | resumable transcription checkpoints | PR #30 branch | Draft; integrate after #30 |
| #32 | local ASR performance benchmark/tuning | PR #31 branch | Draft; integrate after #31 |
| #33 | memory-aware ASR admission control | PR #32 branch | Draft; compare/merge logic with #34; likely overlapping |
| #34 | ASR memory admission and single-job guard | PR #32 branch | Draft; compare with #33 and #48 before selecting one coherent implementation |
| #27 | automatic processing of uploaded/YouTube videos | `main` | Draft; review against the newer ingestion queue/checkpoint stack |

**Important:** A PR being listed as closed does not prove its code is in `main`; inspect `merged_at`, merge commit and current main tree before relying on it. A PR with a feature-branch base must not be retargeted to `main` casually: doing so can drop required parent commits or duplicate changes.

## 4. Dependency-aware integration order

Use a topological merge order. Do not merge all PRs simultaneously.

### Track A — establish a stable reference/ingestion base

1. Review PR #41 against current `main`; reconcile schema/API changes and keep only one source of truth for pipeline contracts.
2. Merge #41 only after CI, migrations, and compatibility review pass.
3. Merge #43 → #44 → #45 → #46 → #47 in order.
4. Resolve #47 PostgreSQL concurrency failure by fixing the claim/slot algorithm or test isolation—not by weakening the assertion.
5. Rebase/refresh #48 on the accepted #47 integration head; merge after parent CI and ASR acceptance gates pass.
6. Review #42 for changes not already supplied by #48; close or consolidate duplicate implementation only after diff comparison.

### Track B — market data and chart matching

1. Verify actual merge state for #19–#24 and ensure one canonical MT5 collector/tick persistence path.
2. Fix PR #25 import failure; validate bounded historical backfill and gap repair against exported broker history.
3. Fix PR #28 formatting and test failures; validate chart price-axis calibration and exact candle matching on labelled screenshots.
4. Merge #28, then #30 → #31 → #32 in order.
5. Compare #33, #34 and #48 for overlapping memory locks, model cache, RAM admission, and job serialization. Keep one coherent implementation; do not run two competing admission guards.
6. Compare #22 vs #23 for tick persistence duplication and consolidate if needed.

### Track C — strategy research

1. Review PR #40 independently against main and the market-data contract.
2. Require strategy rules to reference immutable transcript/frame/market evidence IDs.
3. Merge only after chronological split, no-look-ahead, realistic cost and out-of-sample tests are in place.
4. Do not use a successful backtest on synthetic or incomplete candles as evidence of profitability.

### Integration release gate

Before each merge:
- inspect changed files, migrations and base/head SHAs;
- confirm all required parent PRs are merged or present in the target integration branch;
- run tests, lint, formatting, type checks where configured;
- inspect latest CI run on the exact head SHA;
- run schema migration and rollback checks;
- update the dependency table and release notes.

No PR is to be merged automatically by this roadmap.

## 5. Phases and definition of done

### Phase 0 — repository health and integration control

**Deliverables**
- one canonical integration branch strategy and PR dependency graph;
- eliminate duplicate/stale PRs after diff comparison;
- deterministic CI, import/lint/format/type checks;
- database migration upgrade and rollback tests;
- versioned test fixtures and reproducible local test instructions.

**Acceptance gate**
- all intended PRs have explicit owner, base, dependency and acceptance checklist;
- CI is green on the exact integration SHA;
- no undocumented schema/API breakage;
- no unresolved duplicate implementation for ASR admission, tick persistence or worker scheduling.

### Phase 1 — reliable video ingestion

**Deliverables**
- streaming upload, size/type validation, checksum and safe filenames;
- ffprobe metadata and corrupt/no-audio handling;
- durable job queue, bounded worker capacity and atomic claims;
- stage checkpoints, idempotent retries and cancellation;
- storage quota, orphan cleanup and disk-full recovery;
- progress/status APIs and structured job logs.

**Acceptance gate**
- Windows real-video upload and processing;
- worker process killed at every stage, then resumed without duplicate/corrupt output;
- duplicate uploads do not create duplicate processing;
- concurrent multi-worker PostgreSQL stress test passes repeatedly;
- disk full, corrupt media, missing source and permission failures are recoverable and visible;
- bounded CPU/RAM/disk use is measured.

### Phase 2 — audio extraction and ASR

**Deliverables**
- deterministic FFmpeg audio extraction and source checksum;
- resumable chunk manifests with per-chunk hashes;
- one-model cache, single-host cross-process lock and bounded scheduling;
- memory preflight/recheck and safe OOM/MKL error mapping;
- language-aware chunk transcription, confidence and review flags;
- benchmark reporting extraction, chunking, model-load, inference, RTF and memory;
- reference-transcript WER/CER evaluation.

**Acceptance gate**
- representative manually labelled multilingual samples (Hindi/Urdu/English as applicable);
- WER/CER target agreed per language and use case, with no hidden language regression;
- one-hour Windows benchmark on target PC with CPU/RAM/version metadata;
- no OOM under the declared low-memory profile;
- crash/restart resumes completed chunks without retranscribing or losing segments;
- 5–10 minute per hour target is reported only if measured end-to-end; otherwise publish measured RTF and realistic ETA.

### Phase 3 — chart vision, OCR and Zone Memory

**Deliverables**
- chart ROI and layout detection;
- OCR for symbol, timeframe, price labels, clock labels and last-price pill;
- calibrated price-axis mapping with confidence/uncertainty;
- candle body/wick geometry and OHLC candidate extraction;
- zone detection with provenance, stable identity and invalidation;
- Zone Memory with conservative reuse and explicit abstention;
- human-labelled chart-frame dataset with hard negatives.

**Acceptance gate**
- held-out TradingView screenshots across zoom, scale, theme, crop, resolution and symbol;
- price-axis calibration error measured in ticks/pips and normalized units;
- candle/OHLC precision and recall reported per field;
- false-positive Zone reuse measured on difficult near-duplicate frames;
- no false-positive rate claimed as zero from a small unit-test set;
- when calibration or identity confidence is insufficient, do not reuse the zone.

### Phase 4 — video/chart/market-time synchronization

**Deliverables**
- preserve video PTS and frame identity;
- detect chart time-axis labels and chart timezone;
- extract multiple video-to-market clock anchors;
- correct broker timezone and DST explicitly;
- estimate offset/drift and uncertainty;
- exact symbol/timeframe/UTC MT5 candle lookup;
- field-level OHLC match score and provenance chain.

**Acceptance gate**
- labelled videos with known chart timestamps and matching broker exports;
- no nearest-bar guessing;
- exact match coverage, unmatched rate, offset/drift and OHLC error reported;
- ambiguity, missing anchor, stale data and DST mismatch all cause abstention;
- every matched candle traces back to source video, frame, chart calibration and broker record.

### Phase 5 — strategy knowledge extraction

**Deliverables**
- transcript/frame evidence-linked observations;
- explicit rules for setup, entry, invalidation, stop, target, exit, timeframe and exceptions;
- distinguish quoted educator statements from model inference;
- contradiction and uncertainty handling;
- human review/correction and immutable version/approval registry;
- strategy export with machine-readable schema.

**Acceptance gate**
- labelled strategy examples with human-reviewed gold annotations;
- per-field precision/recall and unsupported-claim rate;
- every generated rule links to evidence timestamps and frame IDs;
- conflicting or incomplete rules are marked uncertain, never silently filled in;
- version changes preserve audit history.

### Phase 6 — backtesting and robustness

**Deliverables**
- broker-specific OHLC/tick data validation and gap/session handling;
- spread, commission, swap, slippage, latency, margin and fill assumptions;
- chronological train/validation/test splits;
- walk-forward and out-of-sample testing;
- parameter sensitivity, bootstrap/confidence intervals and overfit checks;
- expectancy, profit factor, drawdown, exposure, trade count and cost sensitivity;
- reproducible research reports.

**Acceptance gate**
- no-look-ahead and data leakage tests;
- realistic cost scenarios and broker export reconciliation;
- minimum sample/trade-count criteria declared before evaluation;
- strategy rejected if it fails robustness gates;
- report includes assumptions, uncertainty and failed scenarios, not just net profit.

### Phase 7 — evidence search, RAG and intelligence reasoning

**Deliverables**
- local searchable evidence store and optional open-source local embeddings;
- retrieval with source/time/frame/candle citations;
- contradictory evidence detection;
- confidence calibration and abstention;
- deterministic structured answer format and reproducible evaluation set.

**Acceptance gate**
- every factual strategy answer has traceable citations;
- unsupported answer rate measured on held-out questions;
- contradiction and retrieval-miss tests pass;
- no paid hosted AI API is a hard runtime dependency.

### Phase 8 — dashboard and review workflow

**Deliverables**
- video player synchronized with transcript and frame timeline;
- chart/OCR/Zone inspection and human correction;
- job status, progress, retry and cancellation;
- MT5 data health and time-match review;
- strategy editor/version approvals;
- backtest reports, risk status and audit viewer.

**Acceptance gate**
- full workflow usable without editing database/files manually;
- user corrections persist with author/time/version;
- evidence links open the exact source segment/frame/market bar;
- inaccessible or incomplete evidence is clearly marked.

### Phase 9 — live-stream intelligence and operations

**Deliverables**
- bounded capture, audio/video queues and independent layer workers;
- event-time ordering, late result reconciliation and backpressure;
- per-layer health, queue depth, dropped frames and P50/P95/P99 latency;
- graceful degradation when ASR/OCR/MT5 is delayed;
- stale-data checks and fail-closed no-trade output;
- monitoring, redacted logs, backup/restore, auth and secure deployment.

**Acceptance gate**
- multi-hour soak tests on target hardware;
- measured end-to-end latency and resource ceilings;
- deliberate worker/network/model failures do not create false actionable signals;
- restart/recovery and backup restore drills pass;
- no execution capability enabled.

### Phase 10 — optional demo execution (separate authorization)

Not part of the current completion target. Only consider after Phases 0–9 pass and after separate explicit approval.

Potential requirements: MT5 demo adapter, idempotent order state machine, reconciliation, partial fills/rejections, disconnect recovery, manual approval, max-risk/exposure/drawdown gates, immutable audit log and emergency kill switch. Live trading remains disabled.

## 6. Cross-cutting non-functional requirements

- **Local-first:** no paid AI service required for core processing.
- **Hardware-aware:** default to one ASR worker on low-memory devices; never trade reliability for speculative parallelism.
- **Resource budgets:** CPU, RAM, disk, queue depth and latency have configurable ceilings.
- **Provenance:** every transcript, frame, OCR item, zone, candle and strategy rule carries source/version/time identity.
- **Reproducibility:** store config, model/version, code SHA, source checksum and evaluation report.
- **Security:** authentication/authorization before remote exposure; validate uploads and redact secrets.
- **Safety:** no-trade on uncertainty; preserve the 10% daily loss hard limit; no live execution in this roadmap.
- **Observability:** structured logs, metrics, trace IDs, job-level timing and failure reasons.
- **Testing:** unit + integration + property/concurrency + golden dataset + real Windows acceptance; mocks alone are insufficient.

## 7. Release scorecard template

Update this table only with evidence and links to reports.

| Layer | Implementation | CI | Real-data acceptance | Release status |
|---|---:|---|---|---|
| Repository/integration | TBD | TBD | N/A | Blocked until integration clean |
| Video ingestion | TBD | TBD | Pending Windows crash/recovery | Not accepted |
| Audio/ASR | TBD | Passed on PR #48 snapshot | Pending target-PC WER/RAM/RTF | Not accepted |
| Chart OCR/vision | TBD | TBD | Pending labelled TradingView set | Not accepted |
| Zone Memory | TBD | TBD | Pending false-positive benchmark | Not accepted |
| MT5 market data | TBD | TBD | Pending broker-export reconciliation | Not accepted |
| Time synchronization | TBD | TBD | Pending labelled clock anchors | Not accepted |
| Strategy extraction | TBD | TBD | Pending human gold set | Not accepted |
| Backtesting | TBD | TBD | Pending realistic broker-cost evaluation | Not accepted |
| RAG/reasoning | 0% baseline | N/A | N/A | Not started |
| Dashboard | TBD | TBD | Pending workflow acceptance | Not accepted |
| Live intelligence | TBD | TBD | Pending multi-hour soak | Not accepted |
| Security/operations | TBD | TBD | Pending restore/security drills | Not accepted |

## 8. Immediate next actions (updated 2026-12-13)

1. Refresh all PR metadata and CI checks by exact head SHA; this document's PR inventory is a dated snapshot.
2. Confirm merged status for closed MT5/chart PRs and inspect main tree before treating them as integrated.
3. Review PR #41 and establish the common reference/integration base.
4. Fix PR #47's PostgreSQL atomic-claim concurrency failure; rerun stress tests repeatedly.
5. Refresh PR #48 onto the accepted ingestion head; compare it with #42, #33 and #34 to remove duplicate ASR mechanisms.
6. Repair PR #25 import and PR #28 formatting/CI issues.
7. Run short labelled Windows ASR and chart-frame benchmarks before any full two-hour video rerun.
8. Build the labelled chart/time/MT5 dataset before claiming synchronization or Zone Memory accuracy.
9. Add one end-to-end acceptance test: source video → transcript/frame → calibrated chart event → exact MT5 candle → evidence-linked strategy hypothesis → cost-aware backtest report.
10. Update the scorecard with measured results and only then revise whole-project completion.

## 9. Final end-to-end definition of done

A video is not considered "learned" merely because upload, transcription or OCR completed. An accepted run must preserve original checksums and timestamps; produce reviewed transcript and visual observations; establish chart clock or abstain; calibrate chart prices; match exact broker candles with measured error; preserve human corrections; generate versioned evidence-linked rules; pass leakage-safe, cost-aware out-of-sample backtesting; and present uncertainty and a no-trade result whenever evidence is incomplete.

**No automatic live trade execution is included or enabled by this definition.**
