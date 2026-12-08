# Development Plan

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

## Milestone 3 — Historical video ingestion
- Upload pipeline, metadata, checksums and local storage abstraction.
- Frame/audio extraction and timestamped event records.
- No trading actions.

## Milestone 4 — XAUUSD reconstruction
- Historical MT5 data ingestion.
- Video-to-market synchronization.
- Evidence-backed trade reconstruction and verification states.

## Milestone 5 — Strategy learning and validation
- Original strategy profiles and versioning.
- Backtesting, out-of-sample and walk-forward evaluation.
- Demo validation.

## Milestone 6 — Governed execution
- Broker compatibility checks and MT5 adapter.
- Independent risk supervisor and execution state machine.
- Demo-only execution first; live remains approval-gated.

## Definition of done
Every milestone requires automated tests, documentation, failure-path tests and a review
of security and data integrity. No unverified setup may be promoted to live execution.
