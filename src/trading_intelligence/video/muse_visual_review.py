"""Optional image-based review of ambiguous chart frames through OpenRouter Muse."""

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
    """Raised when the optional Muse visual review cannot complete."""


DEFAULT_MODEL = "meta/muse-ember-1.1:free"
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def review_uncertain_chart_frame(
    image_path: str | Path,
    *,
    ocr_candidates: list[dict[str, Any]],
    rejection_reason: str | None,
    candle_context: dict[str, Any] | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout_seconds: float = 45,
) -> dict[str, Any]:
    """Ask Muse to explain visual ambiguity; its answer is never treated as ground truth."""
    key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not key:
        return {"status": "skipped", "reason": "OPENROUTER_API_KEY_not_configured"}
    path = Path(image_path)
    try:
        image_bytes = path.read_bytes()
    except OSError as exc:
        raise MuseReviewError(f"Cannot read review frame: {path}") from exc
    if not image_bytes:
        raise MuseReviewError("Review frame is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        return {
            "status": "skipped",
            "reason": "image_exceeds_8_mib_limit",
            "image_bytes": len(image_bytes),
        }
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    if mime_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise MuseReviewError(f"Unsupported image type for Muse review: {mime_type}")
    data_url = f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode('ascii')}"
    prompt = {
        "task": (
            "Inspect this trading-chart screenshot. Explain which right-axis numeric labels "
            "are visually legible, which appear to be OCR mistakes or overlays, and why. "
            "Do not guess unreadable digits. Distinguish axis ticks from current-price labels, "
            "crosshair, drawing labels, and UI text. Historical candle data is context only, "
            "not proof of the axis scale. A candle containing the frame time may include " 
            "later high/low/close movement; prefer previous_closed_candle for no-look-ahead " 
            "comparison. Never use a later candle close as the frame-time price. Return concise "
            "JSON with keys: visible_axis_labels, "
            "ambiguous_regions, likely_ocr_errors, visual_observations, limitations."
        ),
        "ocr_candidates": ocr_candidates,
        "rejection_reason": rejection_reason,
        "historical_candle_context": candle_context,
    }
    payload = {
        "model": model or os.getenv("OPENROUTER_MUSE_MODEL", DEFAULT_MODEL),
        "temperature": 0.1,
        "max_tokens": 1200,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": json.dumps(prompt, ensure_ascii=False)},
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
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read(1000).decode("utf-8", errors="replace")
        raise MuseReviewError(f"OpenRouter returned HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise MuseReviewError(f"OpenRouter Muse request failed: {exc}") from exc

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
        raise MuseReviewError("OpenRouter Muse response did not contain review text.")
    return {
        "status": "completed",
        "model": payload["model"],
        "review_status": "ai_explanation_only",
        "explanation": content.strip(),
        "ground_truth_created": False,
        "calibration_authorized": False,
        "zone_reuse_authorized": False,
    }
