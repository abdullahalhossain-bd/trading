"""OpenRouter free-model chain with a Gemini-compatible final fallback."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class ModelTarget:
    provider: str
    base_url: str
    api_key: str
    model: str


def _build_targets(mode: str) -> list[ModelTarget]:
    """Build provider order from environment; secrets are never included in errors."""
    normalized_mode = mode.strip().lower()
    if normalized_mode not in {"text", "vision"}:
        raise ValueError("mode must be either 'text' or 'vision'.")

    targets: list[ModelTarget] = []
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    openrouter_url = os.getenv(
        "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
    ).rstrip("/")
    if openrouter_key:
        env_name = (
            "OPENROUTER_VISION_MODELS"
            if normalized_mode == "vision"
            else "OPENROUTER_TEXT_MODELS"
        )
        defaults = (
            "google/gemma-4-26b-a4b-it:free,openrouter/free"
            if normalized_mode == "vision"
            else "meta/muse-ember-1.1:free,google/gemma-4-31b:free,openrouter/free"
        )
        for raw_model in os.getenv(env_name, defaults).split(","):
            model = raw_model.strip()
            if model:
                targets.append(
                    ModelTarget("openrouter", openrouter_url, openrouter_key, model)
                )

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_url = os.getenv(
        "GEMINI_OPENAI_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai",
    ).rstrip("/")
    gemini_model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash").strip()
    if gemini_key and gemini_model:
        targets.append(ModelTarget("gemini", gemini_url, gemini_key, gemini_model))

    return targets


def chat_completion_with_free_fallback(
    messages: list[dict[str, Any]],
    *,
    mode: str = "text",
    temperature: float = 0.1,
    timeout_seconds: float = 45.0,
) -> dict[str, Any]:
    """Try configured OpenRouter models in order, then Gemini; return first success."""
    if not messages:
        raise ValueError("messages must contain at least one chat message.")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be greater than zero.")

    targets = _build_targets(mode)
    if not targets:
        raise RuntimeError(
            "No API keys configured (OPENROUTER_API_KEY or GEMINI_API_KEY)."
        )

    errors: list[str] = []
    with httpx.Client(timeout=timeout_seconds) as client:
        for index, target in enumerate(targets):
            headers = {
                "Authorization": f"Bearer {target.api_key}",
                "Content-Type": "application/json",
            }
            if target.provider == "openrouter":
                headers["X-Title"] = "Trading Intelligence Platform"

            try:
                response = client.post(
                    f"{target.base_url}/chat/completions",
                    headers=headers,
                    json={
                        "model": target.model,
                        "messages": messages,
                        "temperature": temperature,
                    },
                )
                if response.status_code == 429 or response.status_code >= 500:
                    errors.append(
                        f"{target.provider}:{target.model} -> HTTP {response.status_code}"
                    )
                    if index < len(targets) - 1:
                        time.sleep(min(1.5 * (index + 1), 4.0))
                    continue

                response.raise_for_status()
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                return {
                    "provider": target.provider,
                    "model": target.model,
                    "content": content,
                    "raw": data,
                }
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
                errors.append(f"{target.provider}:{target.model} -> {type(exc).__name__}")
                continue

    raise RuntimeError(f"All configured free-model targets failed: {' | '.join(errors)}")
