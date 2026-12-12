# Platform Roadmap Gap Audit

**Audited branch:** `feat/local-asr-performance-tuning`  
**Audit basis:** repository source, tests, API routes and project documentation inspected on 2026-12-10.  
**Status meaning:** "Implemented" means code exists; it does not mean production-validated. "Partial" means a useful foundation exists but a required integration, real-data validation or operational capability is still missing.

## Executive summary

The repository is beyond a basic scaffold. It already contains local video ingestion, chunked faster-whisper transcription with checkpoints, transcript terminology extraction, chart OCR/geometry candidates, playback-time evidence aggregation, MT5 market-data adapters and collectors, market-structure detectors, unified OHLC analysis, and a fail-closed risk gate.

The largest remaining gap is not another isolated detector. It is **end-to-end evidence validation**: turn source video observations into chart candles with provenance, map video playback time to the chart's market clock, retrieve the exact broker candles, compare them, then evaluate a strategy on clean historical data without look-ahead bias.

No live-trading capability should be enabled until the validation, backtest, portfolio-risk and operational controls below are complete.

## Layer-by-layer status

| Layer | Current state | Remaining work |
|---|---|---|
| 1. Project foundation | Implemented | Run full checks on the target Windows machine; document reproducible setup and supported environment matrix. |
| 2. Database and API persistence | Partial | Finish repository/service separation, database-level append-only audit protection, pagination/filtering, authentication/authorization, migrations and backup/restore drills. |
| 3. Video ingestion | Implemented foundation | Validate upload/import/retry on long real videos; add robust cancellation, cleanup/retention policy and source PTS preservation. |
| 4. Audio extraction and ASR | Implemented foundation | Benchmark real multilingual/code-switched samples on target hardware; optimize CPU/GPU selection, VAD/chunk boundaries, diarization and word-level timing; measure WER and latency. |
| 5. Transcript understanding | Partial | Improve multilingual trading lexicon and numeric/price parsing; add context-aware roles for entry/SL/TP only with evidence; human review workflow and labeled evaluation set. |
| 6. Frame sampling and visual events | Partial | Preserve exact source PTS for variable-frame-rate video; event-triggered adaptive sampling and missed-event evaluation; benchmark OCR/frame quality on representative chart themes. |
| 7. Chart OCR and chart vision | Partial | Validate chart-region/candle extraction on real XAUUSD/BTCUSD screenshots; recover reliable open/close as well as high/low; handle hollow candles, themes, overlays, zoom and compression; calibrated confidence and rejection rules. |
| 8. Observation ledger and multimodal linking | Partial | Link speech/OCR/visual events with source provenance and uncertainty; deduplicate repeated observations; distinguish playback time, source PTS, wall-clock and market time; add reviewer corrections and versioned evidence. |
| 9. Video-to-market synchronization | Partial foundation | Reviewer-gated multi-anchor affine clock calibration, robust outlier handling, drift/residual gates, append-only anchor provenance, and no-extrapolation mapping now exist. Still integrate source PTS to frame evidence and exact broker-candle retrieval; add piecewise handling or explicit rejection for pauses/edits; validate against manually annotated real recordings. |
| 10. MT5 market data | Implemented foundation | Verify actual broker symbols/specifications on the user's terminal; collector supervision/reconnect monitoring; long-range completeness and reconciliation; validate stored bars/ticks against terminal; preserve broker/account provenance. |
| 11. Chart-to-MT5 verification | Partial foundation | Generate chart OHLC candidates from pixels; feed calibrated axis + exact video-market mapping into matcher; persist per-candle verification and field-level errors; real-video acceptance tests. |
| 12. Market structure and pattern analysis | Implemented analytical foundation | Confirmed multi-timeframe context now excludes unfinished higher-timeframe bars; still validate detector behavior across symbols/timeframes/regimes, parameter sensitivity and causal correctness on real broker data. |
| 13. Strategy knowledge extraction | Research foundation | Evidence-linked hypotheses, conservative narration/chart time-keyword candidates, an end-to-end multi-timeframe research orchestrator, and an append-only SQLite version/approval registry exist. Context-aware narration semantics, exceptions/invalidation rules and UI workflow remain. |
| 14. Backtesting and validation | Research foundation | Conservative OHLC simulation, fixed-signal chronological walk-forward evaluation, cost-sensitivity scenarios and a timezone-aware MT5/broker CSV importer exist. An MT5/broker CSV importer, timestamp-gap audit and research CLI are available. Still required: run on actual broker exports, verify symbol/timeframe coverage and costs, model swap/margin/tick fills/latency/portfolio accounting, add strategy fitting strictly within train folds, benchmark and robustness gates. |
| 15. RAG / intelligence reasoning | Not implemented | Local searchable evidence store, embeddings/index, retrieval with timestamp/source citations, contradiction handling, confidence/abstention and reproducible answers. Keep optional local models free/open-source. |
| 16. Portfolio and risk governance | Partial foundation | Risk gate currently always denies execution. Add independently tested max-risk, exposure/correlation, drawdown, daily loss, leverage/margin, stale-data, spread, session and kill-switch checks; immutable approvals and audit trails. |
| 17. Broker execution | Not implemented (intentionally) | Only after all gates: MT5 demo adapter, idempotent order state machine, reconciliation, partial-fill/reject handling, disconnect recovery, manual approval and emergency stop. Live trading remains disabled until separate formal approval. |
| 18. Background processing | Partial | Durable job queue/state, retries with backoff, cancellation, idempotency, worker health, concurrency/resource limits and crash recovery. Current automatic processing is local/background but not a full durable distributed job platform. |
| 19. Frontend/dashboard | Not implemented | Video player with synchronized transcript/chart timeline, evidence review/annotation, job progress, strategy editor, market-data health, backtest reports and audit viewer. |
| 20. Security and production operations | Partial / local-only | Authentication, authorization, secrets management, rate/size limits, secure file handling, dependency/license review, structured metrics/tracing, log redaction, backup/restore, packaging and deployment hardening. API is documented as unauthenticated and localhost-only. |
| 21. Quality and release process | Partial | Keep CI green; add Windows integration job or reproducible local release checklist; coverage thresholds, type checks, performance regression budgets, fixtures/golden datasets and release/version policy. |

## Recommended implementation order

### P0 — prove the data path before adding more AI
1. Validate ASR speed and transcript quality on a short, manually labeled multilingual excerpt; record real-time factor, WER, RAM and CPU usage.
2. Validate frame sampling, OCR and candle geometry on representative real XAUUSD/BTCUSD frames.
3. Preserve source PTS and implement chart-clock anchor extraction with timezone-aware video-to-market mapping.
4. Generate chart OHLC candidates with explicit unknown fields and provenance; compare only against exact MT5 bars.
5. Persist a reviewable video → transcript → frame/OCR → chart candle → MT5 evidence chain.

### P1 — turn observations into validated strategy research
6. Build labeled strategy examples and a human review/correction workflow.
7. Convert approved examples into versioned, explicit strategy rules.
8. Implement realistic backtesting with costs, no-look-ahead tests, out-of-sample and walk-forward validation.
9. Report expectancy, profit factor, drawdown, trade count, exposure and confidence intervals; reject strategies that fail minimum sample/robustness criteria.

### P2 — make the platform usable and reliable
10. Run imported MT5 history through the research package; validate symbol, timezone/DST, gaps and costs against the terminal.
11. Build local evidence search/RAG with citations and contradiction handling.
12. Add durable jobs, progress/cancellation/retry and resource-aware worker scheduling.
13. Build the dashboard and review workflow.
14. Harden authentication, authorization, backups, monitoring and release automation.

### P3 — execution only after explicit governance approval
14. Add demo-only MT5 order adapter and reconciliation.
15. Prove kill-switch, idempotency, risk limits and failure recovery under tests.
16. Keep live execution disabled until independent validation and explicit approval.

## Definition of done for end-to-end video learning

A video is not considered "learned" merely because transcription and OCR completed. A complete accepted run must:

- retain the original video/audio checksum and exact source-relative timing provenance;
- produce transcript segments with language, confidence and review flags;
- produce visual/OCR observations with frame identity, PTS and detector version;
- build a synchronized, uncertainty-aware observation ledger;
- identify symbol, timeframe, chart timezone and market-time anchors or explicitly abstain;
- produce chart-candle candidates with explicit unknowns and pixel/axis provenance;
- retrieve matching broker candles from the exact broker symbol and UTC interval;
- report exact-match coverage and per-field OHLC errors without nearest-bar guessing;
- preserve human corrections and evidence links;
- generate no executable trade instruction from unverified evidence.

## Explicit non-goals until validation passes

- No automatic live trading.
- No treating transcript mentions or OCR labels as executed trades.
- No synthetic MT5 candles to fill gaps.
- No nearest-timestamp matching or guessed market date/timezone.
- No strategy performance claims based only on in-sample data.
- No mandatory paid APIs, hosted models or paid cloud dependencies.

## Immediate next engineering milestone

**Video-to-MT5 evidence verification on real recordings.** This is the highest-leverage next layer because it closes the gap between the existing video/ASR/chart-vision work and trustworthy trading knowledge. More isolated indicators or larger language models will not solve missing market-time alignment or unverified chart prices.
