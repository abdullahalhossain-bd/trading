# Database Schema — Initial Version

## Tables and purpose

| Table | Purpose |
|---|---|
| traders | Trader identity, source channel, candidate/approved status |
| video_sources | Uploaded, YouTube, or browser-observed source metadata |
| videos | Individual video metadata, storage reference, checksum |
| video_events | Timestamped chart, speech, entry, exit, and other detected events |
| evidence | Source-linked text, screenshots, chart observations, verification status |
| strategies | Trader-owned strategy identity and market/timeframe |
| strategy_versions | Immutable-by-convention version snapshots; original and AI variants separated |
| trades | Reconstructed or executed trade records and outcomes |
| trade_evidence | Links trades to supporting evidence |
| audit_logs | Append-oriented record of important actions and governance events |

## Integrity rules

- Foreign keys preserve source relationships.
- Video source URIs are unique.
- External video IDs are unique within a source.
- Strategy version numbers are unique within a strategy.
- New evidence and reconstructed trades default to `unverified`.
- Original strategy versions are represented separately from other version kinds.
- Prices and quantities use fixed-precision numeric columns.
- Timestamps are stored as timezone-aware datetime values where supported.
- JSON fields hold extensible metadata, not substitutes for indexed core fields.

## Audit log

The audit table is append-oriented by application policy. The next persistence milestone
will add a hash-chain service and restrict mutation through repository/service boundaries.
A database administrator can still alter a local SQLite file; stronger tamper resistance
requires controlled production database permissions and external audit backups.

## Migration

The initial Alembic revision is `0001_initial_schema`.

```powershell
alembic upgrade head
alembic current
```

To inspect SQL without applying it:

```powershell
alembic upgrade head --sql
```
