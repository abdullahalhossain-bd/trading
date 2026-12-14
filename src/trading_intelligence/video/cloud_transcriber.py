"""Low-memory Groq Whisper transcription using ffmpeg-compressed audio chunks."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import base64
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv(".env", override=False)
logger = logging.getLogger(__name__)

TRANSCRIPT_FIX_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:i\s*[-]?\s*boss|eye\s*bos|i\s*bus)\b", re.I), "i-bos"),
    (re.compile(r"\b(?:m\.?\s*m\.?\s*s\.?\s*s|minor\s*m\s*s\s*s)\b", re.I), "M. MSS"),
    (re.compile(r"\b(?:m\s*s\s*s|market\s*structure\s*shift)\b", re.I), "MSS"),
    (re.compile(r"\b(?:b\s*o\s*s|break\s*of\s*structure)\b", re.I), "BOS"),
    (re.compile(r"\b(?:f\s*v\s*g|fbg|fair\s*value\s*gap)\b", re.I), "FVG"),
    (re.compile(r"\b(?:i\s*f\s*v\s*g|inverse\s*fvg)\b", re.I), "iFVG"),
    (re.compile(r"\b(?:induce\s*mint|in\s*dues\s*ment|inducment)\b", re.I), "inducement"),
    (
        re.compile(r"\b(?:be\s*side\s*liquidity|by\s*side\s*liquidity)\b", re.I),
        "buy side liquidity",
    ),
    (re.compile(r"\b(?:cell\s*side\s*liquidity)\b", re.I), "sell side liquidity"),
    (re.compile(r"\b(?:ex\s*au\s*usd|xau\s*u\s*s\s*d|gold\s*usd)\b", re.I), "XAUUSD"),
    (re.compile(r"\b(?:o\s*t\s*e)\b", re.I), "OTE"),
    (re.compile(r"\b(?:c\s*e|consequent\s*encroachment)\b", re.I), "CE"),
]

WHISPER_TRADING_PROMPT = (
    "Hinglish trading livestream. Terms: XAUUSD, BTCUSD, USOIL, TradingView, "
    "i-bos, M. MSS, MSS, BOS, FVG, iFVG, OTE, CE, inducement, clearance, "
    "buy side liquidity, sell side liquidity, London session, New York session, "
    "stop loss, take profit, entry, candle close."
)


def fix_transcript_text(text: str) -> str:
    """Normalize common Whisper errors in trading terminology."""
    fixed = text
    for pattern, replacement in TRANSCRIPT_FIX_RULES:
        fixed = pattern.sub(replacement, fixed)
    return re.sub(r"\s+", " ", fixed).strip()


def _split_audio_to_mp3_chunks(
    media_path: str | Path,
    out_dir: Path,
    chunk_seconds: int = 300,
) -> list[Path]:
    """Use ffmpeg to create small 16 kHz mono MP3 chunks without loading WAV into RAM."""
    if type(chunk_seconds) is not int or not 1 <= chunk_seconds <= 600:
        raise ValueError("chunk_seconds must be an integer between 1 and 600.")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for cloud audio chunking.")

    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / "chunk_%04d.mp3"
    cmd = [
        "ffmpeg", "-y", "-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000",
        "-b:a", "48k", "-f", "segment", "-segment_time", str(chunk_seconds),
        str(pattern),
    ]
    subprocess.run(
        cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
    )
    chunks = sorted(out_dir.glob("chunk_*.mp3"))
    if not chunks:
        raise RuntimeError("ffmpeg completed but produced no audio chunks.")
    return chunks


def _transcribe_chunk_with_gemini(
    client: httpx.Client,
    chunk_path: Path,
    gemini_key: str,
    model: str = "gemini-2.5-flash",
) -> list[dict[str, Any]]:
    b64 = base64.b64encode(chunk_path.read_bytes()).decode("ascii")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
    prompt = (
        "Transcribe this Hinglish/English trading audio accurately. "
        "Return ONLY a JSON array of objects with keys start (seconds float), end (seconds float), text (string)."
    )
    resp = client.post(
        url,
        json={
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "audio/mp3", "data": b64}},
                ]
            }],
            "generationConfig": {"temperature": 0.1},
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, list) else []


def transcribe_video_zero_local_ram(
    media_path: str | Path,
    *,
    chunk_seconds: int | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Transcribe compressed chunks with Groq Whisper; no local speech model is loaded."""
    api_key = (api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")).strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required when USE_CLOUD_WHISPER=true.")

    base_url = (base_url or os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")).rstrip("/")
    model = (model or os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")).strip()
    seg_seconds = chunk_seconds or int(os.getenv("SPEECH_CHUNK_SECONDS", "300"))
    if not 1 <= seg_seconds <= 600:
        raise ValueError("SPEECH_CHUNK_SECONDS must be between 1 and 600.")

    all_segments: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="groq_audio_") as tmp:
        chunks = _split_audio_to_mp3_chunks(media_path, Path(tmp), seg_seconds)
        with httpx.Client(timeout=120.0) as client:
            logger.info("[Groq-ASR] Starting %d audio chunks (%s)", len(chunks), model)
            candidate_models = [model] + (["whisper-large-v3"] if model != "whisper-large-v3" else [])
            for idx, chunk_path in enumerate(chunks):
                offset_ms = idx * seg_seconds * 1000
                response = None
                for attempt in range(5):
                    active_model = candidate_models[min(attempt, len(candidate_models) - 1)] if attempt >= 2 else model
                    try:
                        with chunk_path.open("rb") as audio_file:
                            response = client.post(
                                f"{base_url}/audio/transcriptions",
                                headers={"Authorization": f"Bearer {api_key}"},
                                data={
                                    "model": active_model,
                                    "response_format": "verbose_json",
                                    "timestamp_granularities[]": "segment",
                                    "prompt": WHISPER_TRADING_PROMPT,
                                },
                                files={"file": (chunk_path.name, audio_file, "audio/mpeg")},
                            )
                    except httpx.TransportError as exc:
                        logger.warning("[Groq-ASR] chunk %d/%d transport error (%s) -> retrying", idx + 1, len(chunks), exc)
                        time.sleep(3)
                        continue
                    if response.status_code == 429 and attempt < 4:
                        retry_after = response.headers.get("retry-after", "20")
                        try:
                            wait_s = min(max(int(float(retry_after)), 5), 90)
                        except ValueError:
                            wait_s = 20
                        logger.warning(
                            "[Groq-ASR] chunk %d/%d HTTP 429 on %s -> waiting %ss (attempt %d/5)",
                            idx + 1, len(chunks), active_model, wait_s, attempt + 1,
                        )
                        time.sleep(wait_s)
                        continue
                    break
                assert response is not None
                if response.status_code == 429:
                    gem_key = os.getenv("GEMINI_API_KEY", "").strip()
                    if gem_key:
                        logger.warning("[Groq-ASR] chunk %d/%d 429 exhausted -> falling back to Gemini audio", idx + 1, len(chunks))
                        payload = {"segments": _transcribe_chunk_with_gemini(client, chunk_path, gem_key)}
                    else:
                        response.raise_for_status()
                        payload = response.json()
                else:
                    response.raise_for_status()
                    payload = response.json()
                logger.info("[Groq-ASR] chunk %d/%d ok", idx + 1, len(chunks))
                if idx + 1 < len(chunks):
                    time.sleep(2.0)
                for segment in payload.get("segments", []):
                    raw_text = str(segment.get("text", "")).strip()
                    if not raw_text:
                        continue
                    start_ms = offset_ms + round(float(segment.get("start", 0.0)) * 1000)
                    end_ms = offset_ms + round(float(segment.get("end", 0.0)) * 1000)
                    all_segments.append({
                        "start_ms": start_ms,
                        "end_ms": max(start_ms, end_ms),
                        "text": fix_transcript_text(raw_text),
                        "raw_text": raw_text,
                    })

    return all_segments
