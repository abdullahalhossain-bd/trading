# Trading Intelligence Platform

A new, clean-room project for an evidence-first, multimodal trading intelligence system.

## Initial scope

Phase 1 establishes the software foundation only:
- application configuration and structured logging
- FastAPI health endpoint
- database connection foundation
- independent risk-gate interface (safe default: deny execution)
- test and quality tooling

The first research prototype will focus on XAUUSD (Gold). Other supported markets are BTCUSD, USOIL, and broker-available Forex pairs, with equal long-term priority.

## Safety status

This scaffold does **not** place trades. Live execution is intentionally absent.
No strategy signal can reach a broker until data validation, risk governance, demo validation,
and explicit deployment approvals are implemented and tested.

## Requirements

- Python 3.11 or newer
- Windows 10/11, macOS, or Linux

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

## Run the API

```powershell
uvicorn trading_intelligence.api.main:app --reload
```

Open `http://127.0.0.1:8000/health`.

## Run tests and checks

```powershell
pytest
ruff check .
ruff format --check .
```

## Project layout

```text
src/trading_intelligence/
  api/                 HTTP API and health checks
  core/                settings, logging, application lifecycle
  database/            SQLAlchemy engine/session foundation
  governance/          independent safety and execution gate
  modules/             reserved module boundaries
tests/
docs/
config/
scripts/
deployment/
```

See `docs/ARCHITECTURE.md` and `docs/DEVELOPMENT_PLAN.md`.
