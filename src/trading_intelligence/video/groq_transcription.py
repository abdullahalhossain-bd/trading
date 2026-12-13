"""Optional Groq-hosted Whisper transcription helper; local ASR remains independent."""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path
from typing import Any

import httpx


def transcribe_audio_groq_free(
    audio_path: str | Path,
    *,
    language: str | None = None,
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    """Transcribe audio through Groq Whisper with segment and word timestamps."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be greater than zero.")

    base_url = os.getenv(
        "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
    ).rstrip("/")
    model = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo").strip()
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    data: list[tuple[str, str]] = [
        ("model", model),
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "segment"),
        ("timestamp_granularities[]", "word"),
        (
            "prompt",
            (
                "XAUUSD, BTCUSD, USOIL, TradingView, i-bos, BOS, MSS, minor MSS, "
                "M. MSS, FVG, iFVG, OTE, CE, "
                "buy side liquidity, sell side liquidity, clearance, inducement, "
                "London session, New York session, stop loss, take profit."
            ),
        ),
    ]
    if language:
        data.append(("language", language))

    with path.open("rb") as audio_file, httpx.Client(timeout=timeout_seconds) as client:
        response = client.post(
            f"{base_url}/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            data=data,
            files={"file": (path.name, audio_file, mime_type)},
        )
        response.raise_for_status()
        payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Groq transcription response must be a JSON object.")
    return payload
