# Architecture — Foundation

## Design principles

1. Modular boundaries with explicit interfaces.
2. Evidence-first learning: every extracted claim must reference source material.
3. Fail-closed governance: uncertain or unhealthy states cannot authorize execution.
4. Original trader strategy and AI-derived variants remain separate.
5. All important decisions and configuration changes must be auditable.

## Initial runtime

- FastAPI provides a small local control/health API.
- Pydantic Settings loads environment configuration.
- SQLAlchemy provides the database abstraction.
- SQLite is the initial local development database; PostgreSQL is the planned production target.
- The risk gate currently denies all execution.

## Planned data flow

Video source -> timestamped evidence -> trade reconstruction -> historical market alignment
-> strategy profile -> backtest/demo validation -> independent risk review -> governed execution.

Each stage will publish typed events and persist provenance. A later architecture decision
will select the event transport and video/object storage after workload measurement.
