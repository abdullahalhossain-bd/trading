# Development Plan

## Milestone 1 — Foundation (current)
- [x] New clean-room repository scaffold
- [x] Configuration and logging
- [x] API health endpoint
- [x] SQLAlchemy engine foundation
- [x] Fail-closed risk gate
- [x] Initial automated tests
- [x] Define initial SQLAlchemy models and relationships
- [x] Add initial Alembic migration
- [x] Add database model tests
- [ ] Run migrations and test suite on the target Windows machine
- [ ] Review schema against actual ingestion requirements

## Milestone 2 — Persistence
- Define schema and migrations for traders, videos, events, evidence, strategies and trades.
- Add repository layer and database integration tests.
- Add immutable audit records.

## Milestone 3 — Historical video ingestion
- Upload pipeline, metadata, checksums and storage abstraction.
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
