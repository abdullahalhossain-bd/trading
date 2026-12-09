# Development Plan

See [ROADMAP_GAP_AUDIT.md](ROADMAP_GAP_AUDIT.md) for the full layer-by-layer implementation status, remaining work, priorities and end-to-end definition of done.

## Milestone 1 — Foundation
- [x] New clean-room repository scaffold
- [x] Configuration and logging
- [x] API health endpoint
- [x] SQLAlchemy engine foundation
- [x] Fail-closed risk gate
- [x] Initial SQLAlchemy models and relationships
- [x] Initial Alembic migration
- [x] Database model tests
- [ ] Run migrations and full test suite on the target Windows machine

## Milestone 2 — Persistence and API (implementation in progress)
- [x] SQLAlchemy session dependency
- [x] Pydantic request/response schemas
- [x] Trader registration, listing, detail and update API
- [x] Video source and video registration/listing API
- [x] Timestamped video event API
- [x] Evidence registration and listing API
- [x] Strategy registration and immutable-by-API version creation/listing
- [x] Append-only application audit events with SHA-256 hash links
- [x] Audit log read endpoint
- [x] Audit hash-chain verification endpoint
- [x] API persistence and audit-chain integration test added
- [ ] Run test suite and Ruff on the target Windows machine
- [ ] Add pagination, filtering and authentication before any network exposure
- [ ] Add repository/service separation and stricter database-level audit protections

## Milestone 3 — Historical video ingestion (implementation in progress)
- [x] Local MP4/MOV/M4V/MKV/WebM upload API
- [x] Configurable local storage and upload-size limit
- [x] SHA-256 checksum and generated safe filenames
- [x] FFprobe metadata extraction adapter
- [x] FFmpeg timestamp-sampled JPEG frame extraction adapter
- [x] Upload/probe/frame-extraction audit events
- [x] Unit tests for local storage and FFmpeg adapter
- [x] Optional OpenCV frame-quality adapter
- [x] Local upload API integration test added
- [x] SQLite integration tests configured to share in-memory DB across API worker threads
- [x] Free GitHub Actions workflow for pytest and Ruff
- [ ] Run the new video tests and Ruff on the target Windows machine
- [ ] Run integration tests on the target Windows machine with a real sample video
- [ ] Add audio extraction and timestamp-aligned audio segment records
- [x] Add basic OpenCV frame-quality inspection endpoint
- [x] Add OpenCV chart/frame analysis, OCR, chart-region candidates and candle body/wick geometry v3
- [x] Calibrate chart pixel y coordinates from high-confidence OCR price-axis ticks with robust outlier rejection
- [x] Map candle high/low/body pixel edges to unverified price candidates only after axis calibration
- [x] Emit X-ordered partial OHLC candidates from medium-quality candle geometry; keep open/close unknown
- [x] Add confirmed-pivot, close-based BOS/CHoCH detection with no look-ahead
- [x] Add three-candle OHLC fair-value-gap candidates with explicit subsequent mitigation status
- [x] Add last-opposing-candle order-block candidates from confirmed BOS/CHoCH events
- [x] Add equal-high/low liquidity pools and post-confirmation wick-rejection sweep detection
- [x] Add prior-only ATR displacement candle candidates and sweep-to-displacement-to-break inducement sequences
- [ ] Validate partial candle extraction on real XAUUSD/BTCUSD frames
- [ ] Validate price-axis calibration against real XAUUSD/BTCUSD chart frames and add scale/format-specific safeguards
- [ ] Recover verified OHLC semantics (including open/close) from chart-specific candle conventions
- [ ] Add Whisper speech transcription with local model inference
- [x] Map sampled video frames to source best-effort presentation timestamps with residual review states
- [x] Preserve PTS provenance in visual events, chart OCR and observation ledger records
- [x] Detect chart viewport-shift candidates with phase correlation
- [x] Bound chart OCR to regular coverage frames plus visual event frames
- [ ] Benchmark PTS mapping coverage and chart-state recall on labelled real recordings
- No trading actions in this milestone.

## Milestone 4 — XAUUSD reconstruction
- Historical MT5 data ingestion.
- Video-to-market synchronization.
- Evidence-backed trade reconstruction and verification states.

## Milestone 5 — Strategy learning and validation
- [x] Confirmed multi-timeframe structure context; unfinished higher-timeframe bars are excluded as of the analysis timestamp.
- [x] Evidence-linked strategy hypotheses from sweep → displacement → confirmed structure-break sequences.
- [x] Conservative lexical/time-proximity alignment between narration segments and chart events; links remain unverified until human review.
- [x] Conservative OHLC research backtest: next-bar-open entries, explicit stop/target, stop-first ambiguous fills, spread/slippage/commission costs.
- [x] Chronological expanding walk-forward evaluation for fixed, pre-specified signals.
- [x] Cost-sensitivity evaluation for identical fixed signals under multiple spread/slippage/commission assumptions.
- [x] End-to-end strategy research orchestration from multi-timeframe closed-bar structure to evidence-linked hypotheses.
- [x] Append-only SQLite strategy version registry with content hashes, human approval/rejection/revocation records and immutable version rows.
- [x] Audited API review endpoint for strategy versions with reviewer, rationale and one-way approve/reject/revoke transitions.
- [ ] Context-aware narration-to-rule semantic review, exceptions/invalidation semantics and UI workflow.
- [x] Broker/MT5 CSV OHLC importer with explicit broker timezone and UTC normalization; CLI available at `scripts/import_mt5_history.py`.
- [x] OHLC timestamp gap audit that reports possible missing intervals without synthesizing bars.
- [x] Multi-timeframe strategy research CLI at `scripts/run_strategy_research.py`.
- [x] Cost sensitivity evaluation across fixed spread/slippage/commission scenarios.
- [ ] Run imported real MT5 history and calibrate symbol-specific contract costs, swap, margin, tick-level fills and broker execution constraints.
- [ ] Parameter sensitivity, benchmark comparisons, minimum-sample acceptance gates and stress tests against real labelled broker history.
- [ ] Demo validation.

## Milestone 6 — Governed execution
- Broker compatibility checks and MT5 adapter.
- Independent risk supervisor and execution state machine.
- Demo-only execution first; live remains approval-gated.

## Definition of done
Every milestone requires automated tests, documentation, failure-path tests and a review
of security and data integrity. No unverified setup may be promoted to live execution.
