"""Chart line geometry and optional OpenRouter zone interpretation.

Every extracted frame is inspected locally. Only frames with line candidates are
sent to the configured vision model; failures never discard local geometry.
"""

from __future__ import annotations

import base64
import json
import math
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from trading_intelligence.video.zone_memory import lookup_known_zones, remember_zones

PROMPT = """Inspect this trading-chart screenshot. Identify visible drawn/chart lines and
price zones only when visually supported. Include support/resistance, trendlines,
channels, moving averages, VWAP, Bollinger bands, Fibonacci levels, indicator curves,
and manual drawings (rays, arrows, rectangles). Explain what each zone/line appears
to represent and why it may have been drawn, but mark intent as inferred unless a
label explicitly states it. Return ONLY JSON with keys:
{"zones":[{"kind":"support|resistance|supply|demand|trend|channel|indicator|manual_drawing|unknown",
"name":string,"description":string,"reasoning_summary":string,
"color":string|null,"style":string|null,
"coordinates":{"x1":number|null,"y1":number|null,"x2":number|null,"y2":number|null},
"price_level":number|null,"price_range":[number,number]|null,
"confidence":number,"intent_status":"explicit|inferred|unknown"}],
"chart_context":string,"uncertain_items":[string]}.
Coordinates are normalized 0..1 relative to the full image. Never invent prices,
indicator names, or drawing intent. If nothing is clear, return empty zones.
Do not provide a trade recommendation."""


class ZoneAnalysisUnavailable(RuntimeError):
    """Raised when local chart geometry or remote vision analysis is unavailable."""


def check_ollama_model(
    base_url: str,
    model: str,
    *,
    timeout_seconds: float = 5.0,
) -> dict[str, Any]:
    """Check Ollama reachability and model installation before spending frame-analysis calls."""
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/tags",
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return {
            "available": False,
            "service_available": False,
            "model_available": False,
            "reason": "ollama_unavailable",
            "error": str(exc)[:300],
        }

    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return {
            "available": False,
            "service_available": True,
            "model_available": False,
            "reason": "invalid_ollama_model_registry",
        }
    installed = {
        str(item.get("name") or item.get("model") or "").strip()
        for item in models
        if isinstance(item, dict)
    }
    model_name = model.strip()
    model_available = model_name in installed or (
        ":" not in model_name
        and any(name.startswith(f"{model_name}:") for name in installed)
    )
    return {
        "available": model_available,
        "service_available": True,
        "model_available": model_available,
        "reason": None if model_available else "ollama_model_not_installed",
        "installed_models": sorted(name for name in installed if name),
    }


def detect_line_candidates(frame_path: Path) -> dict[str, Any]:
    """Extract geometric line segments locally from one frame."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise ZoneAnalysisUnavailable(
            "Install video dependencies: pip install -e '.[video]'"
        ) from exc
    image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ZoneAnalysisUnavailable(f"Cannot decode frame: {frame_path.name}")
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    raw = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=55,
        minLineLength=max(24, min(width, height) // 18),
        maxLineGap=12,
    )
    segments = []
    if raw is not None:
        for item in raw[:250]:
            x1, y1, x2, y2 = (int(value) for value in item[0])
            dx, dy = x2 - x1, y2 - y1
            length = float((dx * dx + dy * dy) ** 0.5)
            angle = float(math.degrees(math.atan2(dy, dx)))
            color = image[
                max(0, min(height - 1, (y1 + y2) // 2)), max(0, min(width - 1, (x1 + x2) // 2))
            ].tolist()
            segments.append(
                {
                    "x1": round(x1 / width, 5),
                    "y1": round(y1 / height, 5),
                    "x2": round(x2 / width, 5),
                    "y2": round(y2 / height, 5),
                    "length_px": round(length, 2),
                    "angle_degrees": round(angle, 2),
                    "sampled_bgr": color,
                    "orientation": "horizontal"
                    if abs(angle) <= 12 or abs(angle) >= 168
                    else "vertical"
                    if 78 <= abs(angle) <= 102
                    else "diagonal",
                }
            )
    return {
        "frame": frame_path.name,
        "image_width": width,
        "image_height": height,
        "detector": "opencv_hough_line_segments_v1",
        "candidate_count": len(segments),
        "segments": segments,
    }


def _openrouter_interpret(frame_path: Path, model: str, api_key: str) -> dict[str, Any]:
    mime = "image/jpeg" if frame_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    encoded = base64.b64encode(frame_path.read_bytes()).decode("ascii")
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
                ],
            }
        ],
        "temperature": 0.1,
        "max_tokens": 1600,
        "stream": False,
    }
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": "Trading Intelligence Platform",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ZoneAnalysisUnavailable(f"OpenRouter request failed: {exc}") from exc
    message = payload["choices"][0]["message"]
    text = message.get("content") or ""
    if isinstance(text, list):
        text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
    text = re.sub(r"^\s*```(?:json)?|\```\s*$", "", str(text), flags=re.IGNORECASE)
    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ZoneAnalysisUnavailable("OpenRouter returned non-JSON zone analysis.") from exc
    if not isinstance(result, dict) or not isinstance(result.get("zones", []), list):
        raise ZoneAnalysisUnavailable("OpenRouter zone response has an invalid schema.")
    return result


def _ollama_interpret(
    frame_path: Path,
    model: str,
    base_url: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    """Request structured chart interpretation from a local Ollama vision model."""
    encoded = base64.b64encode(frame_path.read_bytes()).decode("ascii")
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
        "messages": [
            {
                "role": "user",
                "content": PROMPT,
                "images": [encoded],
            }
        ],
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ZoneAnalysisUnavailable(f"Ollama request failed: {exc}") from exc
    message = body.get("message")
    text = message.get("content", "") if isinstance(message, dict) else ""
    try:
        result = json.loads(str(text))
    except json.JSONDecodeError as exc:
        raise ZoneAnalysisUnavailable("Ollama returned non-JSON zone analysis.") from exc
    if not isinstance(result, dict) or not isinstance(result.get("zones", []), list):
        raise ZoneAnalysisUnavailable("Ollama zone response has an invalid schema.")
    return result


def analyze_frame_zones(
    frame_path: Path,
    *,
    model: str,
    api_key: str,
    symbol: str = "",
    timeframe: str = "",
    memory_path: Path | None = None,
    video_id: int = 0,
    frame_index: int = 0,
    price_scale_signature: str = "",
    backend: str = "ollama",
    ollama_base_url: str = "http://127.0.0.1:11434",
    timeout_seconds: float = 45,
    allow_ai: bool = True,
    ollama_status: dict[str, Any] | None = None,
    max_retries: int = 1,
    geometry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect locally, reuse a reliable known zone, or request semantic interpretation."""
    geometry = geometry if isinstance(geometry, dict) else detect_line_candidates(frame_path)
    result: dict[str, Any] = {
        "frame": frame_path.name,
        "geometry": geometry,
        "ai_status": "not_sent",
        "ai_model": model,
        "zones": [],
        "chart_context": "",
        "uncertain_items": [],
        "ai_retryable": False,
        "ai_attempts": 0,
    }
    if memory_path is not None and symbol and timeframe:
        known = lookup_known_zones(
            memory_path,
            symbol=symbol,
            timeframe=timeframe,
            geometry=geometry,
            price_scale_signature=price_scale_signature,
        )
        if known is not None:
            result.update(
                {
                    "ai_status": "reused_from_memory",
                    "zones": known["zones"],
                    "chart_context": known.get("chart_context", ""),
                    "uncertain_items": known.get("uncertain_items", []),
                    "memory_key": known["memory_key"],
                    "memory_match": known["memory_match"],
                    "ai_skip_reason": "reused_known_zone_memory",
                }
            )
            return result
    if geometry["candidate_count"] < 2:
        result["ai_skip_reason"] = "insufficient_line_candidates"
        return result
    if not allow_ai:
        result["ai_skip_reason"] = "ai_review_budget_exhausted"
        return result
    selected_backend = backend.strip().lower()
    if (
        selected_backend == "ollama"
        and ollama_status is not None
        and not ollama_status.get("available", False)
    ):
        result.update(
            {
                "ai_status": "deferred",
                "ai_retryable": True,
                "ai_skip_reason": ollama_status.get("reason", "ollama_unavailable"),
                "ai_backend_health": ollama_status,
            }
        )
        if ollama_status.get("error"):
            result["ai_error"] = str(ollama_status["error"])[:400]
        return result
    if selected_backend == "openrouter" and not api_key:
        result["ai_skip_reason"] = "openrouter_api_key_not_configured"
        return result
    if selected_backend not in {"ollama", "openrouter"}:
        result["ai_skip_reason"] = "unsupported_vision_backend"
        result["configured_backend"] = selected_backend
        return result
    attempts_allowed = 1 + max(0, min(max_retries, 3)) if selected_backend == "ollama" else 1
    last_error: Exception | None = None
    for attempt in range(1, attempts_allowed + 1):
        try:
            if selected_backend == "ollama":
                interpretation = _ollama_interpret(
                    frame_path, model, ollama_base_url, timeout_seconds
                )
            else:
                interpretation = _openrouter_interpret(frame_path, model, api_key)
            result.update(interpretation)
            result["ai_provider"] = selected_backend
            result["ai_status"] = "sent_and_completed"
            result["ai_retryable"] = False
            result["ai_attempts"] = attempt
            if memory_path is not None and symbol and timeframe:
                result["memory_saved"] = remember_zones(
                    memory_path,
                    symbol=symbol,
                    timeframe=timeframe,
                    geometry=geometry,
                    interpretation=result,
                    video_id=video_id,
                    frame_index=frame_index,
                    price_scale_signature=price_scale_signature,
                )
            last_error = None
            break
        except Exception as exc:
            last_error = exc
            result["ai_attempts"] = attempt
    if last_error is not None:
        result["ai_status"] = "sent_but_failed"
        result["ai_retryable"] = True
        result["ai_error"] = str(last_error)[:400]
    return result
