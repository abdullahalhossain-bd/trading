"""Optional local Ollama or OpenRouter image review for ambiguous chart frames."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class MuseReviewError(RuntimeError):
    """Raised when the optional Muse/vision review cannot complete."""


DEFAULT_OPENROUTER_MODEL = "meta/muse-ember-1.1:free"
DEFAULT_OLLAMA_MODEL = "qwen3-vl:8b"
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def _review_prompt(
    ocr_candidates: list[dict[str, Any]],
    rejection_reason: str | None,
    candle_context: dict[str, Any] | None,
) -> str:
    prompt = {
        "task": (
            "Inspect this trading-chart screenshot. Explain which right-axis numeric labels "
            "are visually legible, which appear to be OCR mistakes or overlays, and why. "
            "Do not guess unreadable digits. Distinguish axis ticks from current-price labels, "
            "crosshair, drawing labels, and UI text. Historical candle data is context only, "
            "not proof of the axis scale. A candle containing the frame time may include later "
            "high/low/close movement; prefer previous_closed_candle for no-look-ahead comparison. "
            "Never use a later candle close as the frame-time price. Return concise JSON "
            "with keys: visible_axis_labels, ambiguous_regions, likely_ocr_errors, "
            "visual_observations, limitations."
        ),
        "ocr_candidates": ocr_candidates,
        "rejection_reason": rejection_reason,
        "historical_candle_context": candle_context,
    }
    return json.dumps(prompt, ensure_ascii=False)


def _extract_response_text(body: dict[str, Any], provider: str) -> str:
    if provider == "ollama":
        message = body.get("message")
        content = message.get("content") if isinstance(message, dict) else None
    else:
        choices = body.get("choices")
        content = (
            choices[0].get("message", {}).get("content")
            if isinstance(choices, list) and choices
            else None
        )
    if isinstance(content, list):
        content = "\n".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    if not isinstance(content, str) or not content.strip():
        raise MuseReviewError(f"{provider} vision response did not contain review text.")
    return content.strip()


def review_uncertain_chart_frame(
    image_path: str | Path,
    *,
    ocr_candidates: list[dict[str, Any]],
    rejection_reason: str | None,
    candle_context: dict[str, Any] | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout_seconds: float = 45,
    backend: str | None = None,
    ollama_base_url: str | None = None,
) -> dict[str, Any]:
    """Explain visual ambiguity using local Ollama by default or explicit OpenRouter.

    Model output is explanatory only. It never changes OCR prices, calibration,
    ground truth, zone memory, or trading permissions.
    """
    path = Path(image_path)
    try:
        image_bytes = path.read_bytes()
    except OSError as exc:
        return {"status": "failed", "reason": f"cannot_read_frame: {exc}"}
    if not image_bytes:
        return {"status": "failed", "reason": "review_frame_is_empty"}
    if len(image_bytes) > MAX_IMAGE_BYTES:
        return {
            "status": "skipped",
            "reason": "image_exceeds_8_mib_limit",
            "image_bytes": len(image_bytes),
        }
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    if mime_type not in {"image/jpeg", "image/png", "image/webp"}:
        return {"status": "skipped", "reason": "unsupported_image_type", "mime_type": mime_type}

    image_base64 = base64.b64encode(image_bytes).decode("ascii")
    prompt_text = _review_prompt(ocr_candidates, rejection_reason, candle_context)
    provider = (backend or os.getenv("VIDEO_MUSE_BACKEND", "ollama")).strip().lower()

    if provider == "ollama":
        selected_model = model or os.getenv("OLLAMA_VISION_MODEL", DEFAULT_OLLAMA_MODEL)
        base_url = (
            ollama_base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        ).rstrip("/")
        payload = {
            "model": selected_model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
            "messages": [
                {
                    "role": "user",
                    "content": prompt_text,
                    "images": [image_base64],
                }
            ],
        }
        request = Request(
            f"{base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    elif provider == "openrouter":
        key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not key:
            return {"status": "skipped", "reason": "OPENROUTER_API_KEY_not_configured"}
        selected_model = model or os.getenv(
            "OPENROUTER_MUSE_MODEL", DEFAULT_OPENROUTER_MODEL
        )
        data_url = f"data:{mime_type};base64,{image_base64}"
        payload = {
            "model": selected_model,
            "temperature": 0.1,
            "max_tokens": 1200,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        }
        request = Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/abdullahalhossain-bd/trading",
                "X-Title": "Trading Intelligence Platform",
            },
            method="POST",
        )
    else:
        return {
            "status": "skipped",
            "reason": "unsupported_vision_backend",
            "configured_backend": provider,
        }

    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
        explanation = _extract_response_text(body, provider)
    except HTTPError as exc:
        detail = exc.read(1000).decode("utf-8", errors="replace")
        return {
            "status": "failed",
            "provider": provider,
            "model": selected_model,
            "reason": f"http_{exc.code}: {detail}",
        }
    except (URLError, TimeoutError, OSError, json.JSONDecodeError, MuseReviewError) as exc:
        reason = str(exc)[:400]
        if provider == "ollama" and isinstance(exc, URLError):
            reason = "ollama_not_running_or_unreachable"
        return {
            "status": "failed",
            "provider": provider,
            "model": selected_model,
            "reason": reason,
        }

    return {
        "status": "completed",
        "provider": provider,
        "model": selected_model,
        "review_status": "ai_explanation_only",
        "explanation": explanation,
        "ground_truth_created": False,
        "calibration_authorized": False,
        "zone_reuse_authorized": False,
    }
