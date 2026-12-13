# Complete Video-to-Strategy Learning — File-by-File Implementation Checklist

**Repository:** `abdullahalhossain-bd/trading`  
**Target branch:** `main`  
**Baseline audited:** `2c80dcc8c4f7fedd0d2f56947348eb7d9c898caa`  
**Audit date:** 2026-12-13

> This is an implementation plan grounded in the current main-branch tree. A module marked EXISTING means code is present, not that real-video accuracy or end-to-end acceptance has passed. Do not mark a phase complete from unit tests alone.

## 1. Product acceptance contract

One supported YouTube URL must be able to produce a reviewable, provenance-preserving research package containing:

1. original video identity, media hash, source PTS and speaker-attributed transcript;
2. timestamped chart/frame observations with OCR, geometry and confidence;
3. a verified mapping from video playback time to broker UTC market time, or an explicit unmapped/rejected status;
4. independently sourced broker candles and field-level chart-to-market matching evidence;
5. a trader-specific decision profile covering TAKE, REJECT, WAIT, MANAGE and EXIT decisions;
6. versioned strategy rules with entry, stop, targets, management, invalidation, no-trade conditions, exceptions and contradictory evidence;
7. deterministic compiled research rules, with unsupported/ambiguous language kept non-executable;
8. realistic historical research results, walk-forward and out-of-sample reports;
9. immutable source/evidence links, review decisions, uncertainty and strategy version history.

**Safety contract:** This pipeline is research/education only. It must not submit live orders. Missing, stale, conflicting, unverified or out-of-range evidence must fail closed and remain `UNVERIFIED`, `AMBIGUOUS`, `BLOCKED` or `REVIEW_REQUIRED`. A profitable backtest is not proof of future profitability.

## 2. Current main-branch inventory and file ownership

### A. Video ingestion and processing

| Current file | Action | Responsibility / remaining work |
|---|---|---|
| `src/trading_intelligence/video/youtube.py` | REUSE + HARDEN | YouTube-only URL validation/download. Move potentially long download work out of the API request into a durable source-download job; preserve source URL, video ID, metadata and download provenance. |
| `src/trading_intelligence/video/media_validation.py` | REUSE | Validate downloaded media; add fixtures for malformed, truncated, oversized and unsupported media. |
| `src/trading_intelligence/video/pipeline.py` | MODIFY | Make stage contracts explicit and connect transcript, speaker, frame, market-time, market matching, trader learning and strategy research through persisted artifact IDs. Never treat a queued job as completed learning. |
| `src/trading_intelligence/video/worker.py` | REUSE + HARDEN | Durable worker, lease/heartbeat and resource guards exist. Add cancellation propagation, source-download stage handling and end-to-end recovery tests. |
| `src/trading_intelligence/video/job_queue.py` | REUSE + HARDEN | Preserve idempotency and retry semantics; add explicit job types/stage status for source download, analysis, matching and research. |
| `src/trading_intelligence/video/stage_checkpoints.py` | REUSE | Keep content fingerprints and artifact records. Ensure each downstream artifact fingerprint includes upstream model/rule versions and reviewer corrections. |
| `src/trading_intelligence/video/storage.py` | REUSE + HARDEN | Keep immutable source media and artifact provenance; define retention, cleanup and disk quota behavior. |
| `src/trading_intelligence/api/routes/videos.py` or existing video route modules | MODIFY | Keep URL submission, upload, progress and evidence endpoints; return job identifiers immediately once source download is moved to background work. Confirm actual route module before editing. |
| `tests/test_youtube_ingestion.py`, `tests/test_video_ingestion_e2e.py`, `tests/test_video_worker.py` | EXTEND | Add long-video, retry, cancellation, duplicate URL, unavailable video, download timeout and full URL-to-final-artifact tests. |

### B. Speech, speaker and transcript understanding

| Current file | Action | Responsibility / remaining work |
|---|---|---|
| `src/trading_intelligence/video/transcription.py` | REUSE + HARDEN | ASR, segment timestamps and resumable transcription. Measure multilingual/code-switched accuracy and timing on labelled real videos. |
| `src/trading_intelligence/video/transcript_analysis.py` | MODIFY | Extract decision statements and trading entities with context, negation, numeric/price normalization and uncertainty. |
| `src/trading_intelligence/video/transcript_refinement.py` | REUSE + EXTEND | Preserve raw transcript separately from corrected/normalized transcript; never discard original words. |
| `src/trading_intelligence/video/qwen_transcript_intelligence.py` | REUSE + GUARD | Optional local-model interpretation; require structured output validation, evidence spans and abstention when unsupported. |
| `src/trading_intelligence/learning/speaker_identity.py` | REUSE + VALIDATE | Speaker identity candidates; validate speaker continuity and avoid merging different speakers. |
| `src/trading_intelligence/learning/speaker_persistence.py` | REUSE | Persist speaker profiles and provenance; add merge/split review workflow. |
| `src/trading_intelligence/learning/trader_behavioral_playbook.py` | MODIFY | Extend explicit traits into decision contexts, TAKE/REJECT/WAIT/MANAGE/EXIT examples, conditions, exceptions and counterexamples. Keep evidence quote and transcript time on every trait. |
| `tests/test_transcript_analysis.py`, `tests/test_trader_behavioral_playbook.py`, `tests/learning/test_speaker_identity.py` | EXTEND | Add negation, mixed language, numeric prices, speaker overlap, conflicting statements and timestamp-grounding fixtures. |

### C. Chart vision and video evidence

| Current file | Action | Responsibility / remaining work |
|---|---|---|
| `src/trading_intelligence/video/frame_timeline.py` | REUSE + VERIFY | Preserve source PTS and playback timestamp; test variable-frame-rate videos and discontinuities. |
| `src/trading_intelligence/video/sampling.py` | MODIFY | Add event-triggered/adaptive sampling while retaining reproducible frame selection and source PTS. |
| `src/trading_intelligence/video/chart_vision.py` | MODIFY | Consolidate chart-region, OCR, candle geometry, labels and uncertainty into evidence records; do not promote pixels directly to broker truth. |
| `src/trading_intelligence/video/candle_geometry.py` | REUSE + CALIBRATE | Validate candle body/wick and hollow-candle geometry across themes, zoom levels and compression. |
| `src/trading_intelligence/video/chart_price_axis.py`, `price_axis_calibration.py` | REUSE + CALIBRATE | Require labelled real-chart calibration sets; retain price-axis uncertainty and reject uncalibrated price estimates. |
| `src/trading_intelligence/video/zone_intelligence.py`, `zone_evidence.py`, `frame_evidence_review.py` | REUSE + EXTEND | Preserve candidate zones, raw AI observations, human corrections and independent approval. |
| `src/trading_intelligence/video/observation_ledger.py` | MODIFY | Make the canonical ledger link transcript segments, speaker IDs, frame PTS, visual detections, market timestamps, broker candles, confidence and counter-evidence. |
| `tests/test_chart_vision.py`, `tests/test_candle_geometry.py`, `tests/test_video_observation_ledger.py` | EXTEND | Build a labelled gold/BTC chart dataset and measure precision, recall, price error, candle error and temporal localization. |

### D. Video-to-market time and broker-candle matching

| Current file | Action | Responsibility / remaining work |
|---|---|---|
| `src/trading_intelligence/video/market_clock_calibration.py` | REUSE + HARDEN | Multi-anchor, reviewer-verified affine mapping already exists. Add explicit segmentation/rejection for edits, pauses and playback-speed changes; no extrapolation. |
| `src/trading_intelligence/video/market_time.py` | REUSE + EXTEND | Normalize broker time, UTC, DST and session boundaries; preserve original timezone and conversion provenance. |
| `src/trading_intelligence/video/market_data.py` | MODIFY | Resolve exact broker symbol/timeframe and retrieve a bounded candle window only after trustworthy market-time calibration. |
| `src/trading_intelligence/video/chart_matching.py` | MODIFY | Add field-level chart-vs-broker OHLC matching, tolerance by instrument/price scale, candle sequence alignment and explicit mismatch reasons. |
| `src/trading_intelligence/video/structure_reconciliation.py` | REUSE + EXTEND | Reconcile chart event candidates with independently computed closed-bar market structure. |
| `src/trading_intelligence/market_data/symbol_discovery.py` | REUSE | Map requested symbols to broker-specific symbols (for example XAUUSD vs XAUUSDm); persist broker and symbol-spec provenance. |
| `src/trading_intelligence/market_data/repository.py`, `collector.py`, `gaps.py`, `reliability.py` | REUSE + HARDEN | Verify candle completeness, gap recovery, duplicate handling and broker feed provenance before research. |
| `tests/test_market_clock_calibration.py`, `tests/test_video_chart_matching.py`, `tests/test_mt5_symbol_discovery.py`, `tests/test_market_data_reliability.py` | EXTEND | Add manually annotated real-video anchors and broker candle ground truth. Synthetic tests alone do not satisfy acceptance. |

### E. Trader thinking and decision reconstruction

| Current file | Action | Responsibility / remaining work |
|---|---|---|
| `src/trading_intelligence/learning/trader_thinking_engine.py` | MODIFY | Build a temporal decision graph: context → observation → hypothesis → confirmation → decision → execution/management → outcome. Include TAKE, REJECT, WAIT, MODIFY, EXIT and UNKNOWN. |
| `src/trading_intelligence/learning/trader_behavioral_playbook.py` | MODIFY | Maintain trader-specific execution style, sessions, news policy, risk and management rules with supporting and contradicting examples. |
| `src/trading_intelligence/learning_orchestrator.py` | REFACTOR | Make this the single orchestration entry point. Remove duplicate decision-observation extraction; ensure an empty second extraction cannot overwrite a valid profile. Align its docstring with the actual bridge/backtest modules and make every output status explicit. |
| NEW `src/trading_intelligence/learning/decision_graph.py` | CREATE | Typed decision nodes/edges with source spans, chart evidence, market context, conditions, decision and confidence. |
| NEW `src/trading_intelligence/learning/decision_reconstruction.py` | CREATE | Align transcript statements and chart/market events into decision episodes; preserve unresolved ordering and ambiguity. |
| NEW `src/trading_intelligence/learning/trader_profile_merger.py` | CREATE | Merge profiles across videos with source weighting, chronology, contradictions and version history; never silently overwrite. |
| NEW `src/trading_intelligence/learning/rule_conflict_engine.py` | CREATE | Detect mutually exclusive rules, conditional exceptions, changed preferences and counterexamples. |
| `tests/test_trader_thinking_engine.py`, `tests/test_trader_behavioral_playbook.py` | EXTEND | Add annotated TAKE/REJECT pairs for equivalent setups, exceptions, ambiguous reasoning and cross-video profile consistency. |

### F. Strategy knowledge, compilation and versioning

| Current file | Action | Responsibility / remaining work |
|---|---|---|
| `src/trading_intelligence/video/strategy_research.py` | REUSE + EXTEND | Keep research hypotheses separate from confirmed trader rules; attach exact evidence and market context. |
| `src/trading_intelligence/strategy_research.py` | REUSE + EXTEND | Multi-timeframe closed-bar research; add deterministic strategy specification generation only from approved, sufficiently explicit rules. |
| `src/trading_intelligence/strategy_research_pipeline.py` | MODIFY | Connect video-derived hypotheses, verified market data, decision evidence and review status into a reproducible research package. |
| `src/trading_intelligence/strategy_registry.py` | REUSE + EXTEND | Immutable versions and append-only approvals exist. Add schema version, parent version, evidence manifest hash, validation report reference and explicit lifecycle transitions. |
| `src/trading_intelligence/strategy_signal_bridge.py` | MODIFY | Generalize beyond the current wick-sweep/body-break entry modes through a versioned condition DSL; keep causal close-time signals and next-bar execution. |
| NEW `src/trading_intelligence/learning/strategy_knowledge_extractor.py` | CREATE | Convert approved decision episodes into normalized setup, entry, stop, target, management, invalidation, no-trade and exception rules. |
| NEW `src/trading_intelligence/learning/strategy_compiler.py` | CREATE | Compile only supported typed conditions to deterministic rule objects; reject unknown operators, missing fields and unsupported natural-language assumptions. |
| NEW `src/trading_intelligence/strategy/strategy_specification.py` | CREATE | Versioned typed schema for symbols, timeframes, contexts, entry/exit, risk, costs, constraints and evidence references. |
| `tests/test_strategy_registry.py`, `tests/test_strategy_signal_bridge.py`, `tests/test_strategy_research_pipeline.py` | EXTEND | Round-trip serialization, immutability, version lineage, invalid/ambiguous rules, causal signals and evidence traceability. |

### G. Backtesting and validation

| Current file | Action | Responsibility / remaining work |
|---|---|---|
| `src/trading_intelligence/research_backtest.py` | MODIFY | Keep the conservative OHLC research simulator but clearly model limitations. Add instrument contract specifications, bid/ask side, spread, commission, slippage, swap, partial fills and position sizing where supported by data. |
| `src/trading_intelligence/strategy_signal_bridge.py` | MODIFY | Ensure signals are generated only from information available at signal time; add explicit no-look-ahead tests for every rule family. |
| `src/trading_intelligence/learning/auto_self_learning.py` | MODIFY | Gate learning/promotion on data quality, minimum sample, out-of-sample and robustness checks; no promotion from in-sample profit alone. |
| NEW `src/trading_intelligence/research/cost_model.py` | CREATE | Broker/instrument-specific spread, commission, swap, slippage and session cost assumptions with source and timestamp. |
| NEW `src/trading_intelligence/research/walk_forward.py` | CREATE or REUSE existing implementation after audit | Chronological folds, train-only parameter selection, embargo/purge where overlapping trades require it, untouched final holdout. |
| NEW `src/trading_intelligence/research/robustness.py` | CREATE | Parameter sensitivity, Monte Carlo trade-order/resampling, cost stress and minimum-sample gates. |
| NEW `src/trading_intelligence/research/regime_analysis.py` | CREATE | Evaluate trend/range/volatility/session regimes without selecting the best regime after seeing holdout results. |
| `tests/test_research_backtest.py`, `tests/test_cost_sensitivity.py`, `tests/test_walk_forward_research.py` | EXTEND | Broker CSV fixtures, realistic costs, gaps, ambiguous intrabar fills, fold leakage, holdout isolation and reproducibility. |

### H. Evidence search, API and review interface

| Current file / area | Action | Responsibility / remaining work |
|---|---|---|
| `src/trading_intelligence/video/knowledge_context.py` | REUSE + EXTEND | Provide compact source-grounded context; retain video, speaker, timestamp and artifact references. |
| NEW `src/trading_intelligence/rag/evidence_index.py` | CREATE | Local searchable index over transcript spans, frame evidence, decisions, strategy rules and validation reports. |
| NEW `src/trading_intelligence/rag/evidence_retrieval.py` | CREATE | Return ranked evidence with exact source timestamps and provenance; support filters by trader, symbol, timeframe and strategy version. |
| NEW `src/trading_intelligence/rag/contradiction_retrieval.py` | CREATE | Retrieve supporting and contradicting evidence together; never return only confirming examples. |
| Existing API route modules and `docs/API.md` | MODIFY | Expose learning status, decision episodes, strategy versions, evidence references, matching results and validation reports with pagination and access control. |
| NEW frontend/dashboard area | CREATE | Video timeline, transcript/frame alignment, decision graph, evidence review, rule conflicts, strategy comparison and backtest reports. No frontend framework is assumed until the existing app layout is inspected. |
| Existing database models/migrations | MODIFY | Persist typed artifacts, lineage, status transitions and immutable review/audit records; add migration and backup/restore tests. |

## 3. Confirmed integration defect to address first

The current `learning_orchestrator.py` source extracts decision observations and reconstructs the decision profile twice. The second extraction overwrites the first profile and can set it to `None` when no observations are returned. Fix this before adding new learning features:

- extract observations once;
- reconstruct once;
- preserve the explicit insufficient-evidence status;
- add a regression test proving a valid profile is not overwritten;
- update the module docstring, which currently claims there is no OHLC strategy bridge/auto-learning implementation even though separate bridge and auto-learning modules exist.

This is a source-inspection finding; it must be reproduced with a focused test before the fix is considered complete.

## 4. Implementation phases and gates

### Phase 0 — Stabilize current main

- [ ] Run full CI on the exact main head; fix Ruff lint/format failures if present.
- [ ] Reconcile roadmap/documentation snapshot with the actual current commit.
- [ ] Fix and test the duplicate decision extraction/profile overwrite defect.
- [ ] Confirm database migrations and optional dependency setup on Windows.

**Gate:** tests, lint and formatting pass on the same commit; no unreviewed dirty changes.

### Phase 1 — One-link durable video processing

- [ ] Move YouTube download to a durable background source-download job.
- [ ] Preserve source URL/video ID, metadata, media hash, PTS and artifact lineage.
- [ ] Add cancellation, retry, cleanup and long-video acceptance.
- [ ] Produce one canonical processing manifest and progress state.

**Gate:** a real public test video can be submitted once, retried safely, resumed after worker restart and reaches an explicit terminal status with retrievable artifacts.

### Phase 2 — Real chart and MT5 reconstruction

- [ ] Build labelled XAUUSD chart/frame and broker-candle dataset first.
- [ ] Validate chart symbol/timeframe/price-axis/candle extraction.
- [ ] Calibrate at least three verified clock anchors per supported continuous segment.
- [ ] Resolve exact broker symbol and retrieve historical candles.
- [ ] Compare chart-vs-broker OHLC with field-level error and confidence.
- [ ] Reject edited, uncalibrated, ambiguous or out-of-range sections.

**Gate:** independently reviewed real-video examples meet documented candle/time matching thresholds; failures abstain rather than fabricate a match.

### Phase 3 — Trader decision reconstruction

- [ ] Define typed decision episode schema.
- [ ] Link each decision to transcript spans, frames and verified market context.
- [ ] Extract TAKE/REJECT/WAIT/MANAGE/EXIT and reasons.
- [ ] Build decision graphs and trader-specific profiles.
- [ ] Merge cross-video profiles with chronology and conflict handling.
- [ ] Evaluate against manually annotated decision episodes.

**Gate:** held-out video decisions have measured classification/attribution quality and every output can be traced to evidence.

### Phase 4 — Strategy extraction and compiler

- [ ] Define typed strategy specification and rule DSL.
- [ ] Extract entry, stop, target, management, invalidation, no-trade and exception rules.
- [ ] Preserve speaker-specific definitions and contradictory examples.
- [ ] Compile only explicit, approved, supported rules.
- [ ] Store immutable strategy versions with evidence manifest hashes.

**Gate:** compiled rules are deterministic, serializable, causal and reproducible from their source evidence.

### Phase 5 — Backtest and validation

- [ ] Connect compiled strategies to verified broker data.
- [ ] Add realistic instrument/broker costs and execution assumptions.
- [ ] Add chronological walk-forward and untouched out-of-sample tests.
- [ ] Add robustness, regime and sample-size gates.
- [ ] Keep in-sample and out-of-sample metrics separate.
- [ ] Require human approval for promotion.

**Gate:** reproducible research report with data provenance, cost assumptions, drawdown, trade count, out-of-sample and robustness outcomes. No profitability guarantee.

### Phase 6 — Continuous learning, retrieval and dashboard

- [ ] Index evidence locally with source/timestamp references.
- [ ] Retrieve supporting and contradicting evidence.
- [ ] Merge new video evidence without overwriting immutable history.
- [ ] Re-evaluate affected strategy versions when definitions/data change.
- [ ] Provide human review, approval and revocation workflow.
- [ ] Show pipeline, decision, strategy and validation status in dashboard.

**Gate:** a second and subsequent video updates the correct trader profile with versioned changes and full auditability.

## 5. Gold/BTC rollout policy

1. First acceptance instrument: broker-confirmed XAUUSD/XAUUSDm.
2. Second acceptance instrument: broker-confirmed BTCUSD/BTCUSDm.
3. Then expand to selected Forex pairs.
4. Keep USOIL strategy research separate until its contract specification, timezone, costs and data coverage are verified against the unified research engine.

Never assume symbol suffix, tick value, contract size, session or timezone from the display name alone.

## 6. Required test and evidence datasets

- [ ] Real YouTube recordings with permission to process and stable source URLs.
- [ ] Manually labelled transcript spans and speaker IDs.
- [ ] Manually labelled chart frames, chart symbol/timeframe and price-axis anchors.
- [ ] At least three verified chart-clock anchors for each accepted continuous segment.
- [ ] Exact broker/MT5 OHLC exports with symbol specification and timezone.
- [ ] Annotated chart-to-candle matches and mismatches.
- [ ] Trader decision episodes including both TAKE and REJECT examples.
- [ ] Rule exceptions and contradictory examples from the same trader.
- [ ] Chronological train/validation/test split with untouched holdout.

All evaluation datasets must record provenance and version. Do not tune thresholds on the final holdout.

## 7. Global definition of done

A capability is DONE only when all apply:

- [ ] Implemented and integrated on `main`.
- [ ] Unit, integration and regression tests pass.
- [ ] Ruff lint and formatting pass.
- [ ] Representative real-data acceptance test passes.
- [ ] Failure, ambiguity and abstention behavior is tested.
- [ ] Output retains source/evidence lineage and version.
- [ ] Windows/local setup and operational steps are documented.
- [ ] No live-order execution is introduced by this learning pipeline.

## 8. Explicit non-goals for this project phase

- No automatic live order execution.
- No claim that an extracted strategy is profitable because a backtest is positive.
- No forced chart-to-market match when clock or OHLC confidence is insufficient.
- No silent promotion of inferred rules or speaker-specific terminology to universal market definitions.
- No overwriting or deletion of previous strategy/evidence versions.
