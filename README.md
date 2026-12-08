# Trading Intelligence Platform

A new, clean-room project for an evidence-first, multimodal trading intelligence system.

## Initial scope

Phase 1 establishes the software foundation only:
- application configuration and structured logging
- FastAPI health endpoint
- database connection foundation
- local video upload, SHA-256 integrity checks and FFmpeg metadata/frame extraction
- independent risk-gate interface (safe default: deny execution)
- test and quality tooling

The first research prototype will focus on XAUUSD (Gold). Other supported markets are BTCUSD, USOIL, and broker-available Forex pairs, with equal long-term priority.

## Phase 2 API

The local API now includes CRUD-style registration and retrieval endpoints for traders,
video sources, videos, evidence, strategies, and append-only strategy versions.

- API docs: `http://127.0.0.1:8000/docs`
- API prefix: `/api/v1`
- Database schema is managed by Alembic; run `alembic upgrade head` before using data endpoints.
- Important writes append a SHA-256 hash-linked audit event in the same database transaction.
- Strategy versions are create-only through the API; there is no update/delete endpoint.

See [docs/FREE_ONLY_POLICY.md](docs/FREE_ONLY_POLICY.md) for the mandatory no-paid-services
architecture policy.

The API currently has no authentication and is intended for local development only.
Keep it bound to `127.0.0.1`; do not expose it to the public internet.

## Free-only requirement

The project must not require paid APIs, subscriptions, hosted AI services, or paid cloud
infrastructure. Prefer local processing and free/open-source components. Any optional
external service must be clearly marked optional, with cost and free-tier limits disclosed
before integration.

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
pip install -e ".[dev,video]"
Copy-Item .env.example .env
```

## Run the API

```powershell
uvicorn trading_intelligence.api.main:app --reload
```

Open `http://127.0.0.1:8000/health`.

## Video ingestion

Install a free FFmpeg build and make both `ffmpeg` and `ffprobe` available on PATH.
Then upload MP4/MOV/M4V/MKV/WebM files through `POST /api/v1/videos/upload` in
the local Swagger UI at `http://127.0.0.1:8000/docs`. The default upload limit is 2 GiB
and can be changed with `MAX_VIDEO_UPLOAD_MB`. Video files are stored under
`VIDEO_STORAGE_DIR` (default: `data/videos`).

After upload, call `POST /api/v1/videos/{id}/probe` to read duration/stream metadata,
then `POST /api/v1/videos/{id}/extract-frames` to extract timestamp-sampled frames.
Optionally install OpenCV with `pip install -e ".[video]"` and call
`POST /api/v1/videos/{id}/inspect-frames` for basic frame-quality measurements.
These endpoints run locally and do not call a paid API.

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
