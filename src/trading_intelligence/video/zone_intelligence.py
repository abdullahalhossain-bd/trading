"""Chart line geometry and optional Ollama/OpenRouter zone interpretation.

Every extracted frame is inspected locally. Only chart frames with sufficient
line candidates are sent to the configured vision model; failures never discard
local geometry.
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

from trading_intelligence.core.free_llm_router import chat_completion_with_free_fallback
from trading_intelligence.video.zone_memory import lookup_known_zones, remember_zones

PROMPT = """Inspect this trading-chart screenshot. Analyze the central TradingView plot
and the RIGHT-SIDE price scale. Ignore non-chart overlays and interface clutter:
ignore the bottom-left webcam/talking head, bottom-right promotional banner or logo
(including text such as GOAT-NFX), the top disclaimer/banner, like counters (including
500 likes), browser chrome, and unrelated desktop UI. Do not report those overlays
as chart labels, zones, or prices.
Read chart-internal labels when legible, including M. MSS (Minor Market
Structure Shift), MSS, INDUCEMENT, CE (Consequent Encroachment), i-bos, Clearance,
BUY SIDE LIQUIDITY, and SELL SIDE LIQUIDITY. Read the CURRENT chart timeframe from
the top-left chart header on EVERY frame (for example 1h, 1m, or 1); do not carry a
timeframe forward from a previous frame because the trader may switch timeframes.
Also read the instrument and venue header (for example XAUUSD · 1h · FXCM).
Read marked prices from the right-side axis when visible (for example 3,901.22,
3,889.13, 3,873.73, 3,832.60), but never copy examples as observations unless
actually visible. Preserve exact decimal values and distinguish axis labels from
drawn-zone price labels.

When a TradingView Long Position / Short Position risk-reward box is visible,
extract its displayed Entry, Stop Loss (SL), and Target/Take Profit (TP) prices
independently. Read exact labels and values from the box or its measurement tooltip;
do not infer values from approximate pixel position or the axis. If a value is
obscured, cropped, or unreadable, return null and explain it in uncertain_items.
Do not mistake unrelated axis labels or candle prices for box values.
Identify visible drawn/chart lines and price zones only when visually supported.
Include support/resistance, trendlines, channels, moving averages, VWAP, Bollinger
bands, Fibonacci levels, indicator curves, and manual drawings (rays, arrows,
rectangles). Explain what each zone/line appears to represent and why it may have
been drawn, but mark intent as inferred unless a label explicitly states it.
Return ONLY JSON with keys:
{"zones":[{"kind":"support|resistance|supply|demand|trend|channel|indicator|manual_drawing|unknown",
"name":string,"description":string,"reasoning_summary":string,
"color":string|null,"style":string|null,
"coordinates":{"x1":number|null,"y1":number|null,"x2":number|null,"y2":number|null},
"price_level":number|null,"price_range":[number,number]|null,
"confidence":number,"intent_status":"explicit|inferred|unknown"}],
"chart_context":string,
"chart_metadata":{"symbol":string|null,"venue":string|null,
"timeframe_text":string|null,"timeframe_normalized":"1m|3m|5m|15m|30m|1h|4h|1d|1w|other|unknown"},
"structure_labels":[{"label":string,"meaning":"MSS|minor_MSS|inducement|clearance|CE|i-bos|other",
"visible_text":string,"confidence":number}],
"position_boxes":[{"type":"long|short|unknown","entry":number|null,
"stop_loss":number|null,"target":number|null,
"entry_visible":boolean,"stop_loss_visible":boolean,"target_visible":boolean,
"confidence":number,"evidence":string}],
"uncertain_items":[string]}.
Coordinates are normalized 0..1 relative to the full image. Never invent prices,
indicator names, or drawing intent. If nothing is clear, return empty zones.
Do not provide a trade recommendation."""


class ZoneAnalysisUnavailable(RuntimeError):
    """Raised when local chart geometry cannot be inspected."""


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
        for item in raw:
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
    segments.sort(key=lambda seg: seg["length_px"], reverse=True)
    segments = segments[:250]
    return {
        "frame": frame_path.name,
        "image_width": width,
        "image_height": height,
        "detector": "opencv_hough_line_segments_v2",
        "candidate_count": len(segments),
        "segments": segments,
    }


def _clean_json_text(raw_text: Any) -> str:
    """Remove optional Markdown fences from a model response."""
    return re.sub(r"^\s*```(?:json)?|```\s*$", "", str(raw_text), flags=re.IGNORECASE).strip()


def _openrouter_interpret(
    frame_path: Path,
    model: str,
    api_key: str,
    timeout_seconds: float = 90,
) -> dict[str, Any]:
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
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ZoneAnalysisUnavailable(f"OpenRouter request failed: {exc}") from exc
    message = payload["choices"][0]["message"]
    text = message.get("content") or ""
    if isinstance(text, list):
        text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
    cleaned = _clean_json_text(text)
    try:
        result = json.loads(cleaned)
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
        "keep_alive": "15m",
        "options": {"temperature": 0.1, "num_ctx": 8192},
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
    cleaned = _clean_json_text(text)
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ZoneAnalysisUnavailable("Ollama returned non-JSON zone analysis.") from exc
    if not isinstance(result, dict) or not isinstance(result.get("zones", []), list):
        raise ZoneAnalysisUnavailable("Ollama zone response has an invalid schema.")
    return result



def _cloud_interpret(
    frame_path: Path,
    timeout_seconds: float,
) -> dict[str, Any]:
    """Send a chart image to configured OpenRouter free models, then Gemini."""
    mime = "image/jpeg" if frame_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    encoded = base64.b64encode(frame_path.read_bytes()).decode("ascii")
    response = chat_completion_with_free_fallback(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
                ],
            }
        ],
        mode="vision",
        temperature=0.1,
        timeout_seconds=timeout_seconds,
    )
    cleaned = _clean_json_text(response.get("content", ""))
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ZoneAnalysisUnavailable(
            "Cloud vision model returned non-JSON zone analysis."
        ) from exc
    if not isinstance(result, dict) or not isinstance(result.get("zones", []), list):
        raise ZoneAnalysisUnavailable("Cloud vision response has an invalid zone schema.")
    result["_llm_provider"] = response.get("provider")
    result["_llm_model"] = response.get("model")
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
    is_chart_frame: bool = True,
) -> dict[str, Any]:
    """Inspect locally, reuse a reliable known zone, or request semantic interpretation."""
    result: dict[str, Any] = {
        "frame": frame_path.name,
        "geometry": {"frame": frame_path.name, "candidate_count": 0, "segments": []},
        "ai_status": "not_sent",
        "ai_model": model,
        "zones": [],
        "chart_context": "",
        "uncertain_items": [],
    }
    if not is_chart_frame:
        result["ai_skip_reason"] = "non_chart_frame_skipped"
        return result

    geometry = detect_line_candidates(frame_path)
    result["geometry"] = geometry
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
    if selected_backend == "openrouter" and not api_key:
        result["ai_skip_reason"] = "openrouter_api_key_not_configured"
        return result
    if selected_backend not in {"ollama", "openrouter", "cloud"}:
        result["ai_skip_reason"] = "unsupported_vision_backend"
        result["configured_backend"] = selected_backend
        return result
    try:
        if selected_backend == "ollama":
            interpretation = _ollama_interpret(frame_path, model, ollama_base_url, timeout_seconds)
        elif selected_backend == "cloud":
            interpretation = _cloud_interpret(frame_path, timeout_seconds)
        else:
            interpretation = _openrouter_interpret(
                frame_path, model, api_key, timeout_seconds=timeout_seconds
            )
        result.update(interpretation)
        result["ai_provider"] = interpretation.get("_llm_provider", selected_backend)
        result["ai_model"] = interpretation.get("_llm_model", model)
        result["ai_status"] = "sent_and_completed"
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
    except Exception as exc:
        result["ai_status"] = "sent_but_failed"
        result["ai_error"] = str(exc)[:400]
    return result
