# Trading Intelligence Platform

A new, clean-room project for an evidence-first, multimodal trading intelligence system.

## Initial scope

Phase 1 establishes the software foundation only:
- application configuration and structured logging
- FastAPI health endpoint
- database connection foundation
- independent risk-gate interface (safe default: deny execution)
- test and quality tooling

Supported markets include XAUUSD, BTCUSD, USOIL and broker-available Forex pairs.

## API and governance

The local API includes CRUD-style registration and retrieval endpoints for traders, video
sources, videos, evidence, strategies and append-only strategy versions. Important writes
append a SHA-256 hash-linked audit event in the same database transaction.

- API docs: `http://127.0.0.1:8000/docs`
- API prefix: `/api/v1`
- Run `alembic upgrade head` before using data endpoints.
- The API has no authentication and is intended for local development only. Keep it bound to
  `127.0.0.1`; do not expose it to the public internet.

See [docs/FREE_ONLY_POLICY.md](docs/FREE_ONLY_POLICY.md) for the mandatory no-paid-services policy.

## Free-only requirement

The project must not require paid APIs, subscriptions, hosted AI services or paid cloud
infrastructure. Prefer local processing and free/open-source components.

## Safety status

This scaffold does **not** place trades. Live execution is intentionally absent. No strategy
signal can reach a broker until data validation, risk governance, demo validation and explicit
deployment approvals are implemented and tested.

## Requirements and setup (Windows PowerShell)

- Python 3.11 or newer
- FFmpeg and ffprobe available on PATH

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,video,speech]"
Copy-Item .env.example .env
alembic upgrade head
```

## Run the API

```powershell
uvicorn trading_intelligence.api.main:app --reload
```

Open `http://127.0.0.1:8000/health` and Swagger at `http://127.0.0.1:8000/docs`.

## Video and speech intelligence

Upload a video using `POST /api/v1/videos/upload`, then call
`POST /api/v1/videos/{id}/probe` and `POST /api/v1/videos/{id}/extract-frames`.
Optionally inspect frames with `POST /api/v1/videos/{id}/inspect-frames`.

Call `POST /api/v1/videos/{id}/transcribe` to extract mono 16 kHz WAV audio and run local
multilingual transcription with faster-whisper. The default model is `base` on CPU/INT8;
the first run downloads model weights. The endpoint returns timestamped segments and saves
the transcript under `data/videos/processed/video_<id>/audio/`. No paid API is used.

See [docs/VIDEO_INGESTION.md](docs/VIDEO_INGESTION.md) for the full workflow and limitations.

## Tests and checks

```powershell
pytest
ruff check .
ruff format --check .
```
