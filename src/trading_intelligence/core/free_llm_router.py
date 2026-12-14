from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv(".env", override=False)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelTarget:
    provider: str
    base_url: str
    api_key: str
    model: str


class FreeLLMRouter:
    """Small reusable wrapper around the free-model fallback function."""

    def __init__(
        self,
        *,
        mode: str = "text",
        temperature: float = 0.1,
        timeout_seconds: float = 60.0,
    ) -> None:
        if mode not in {"text", "vision"}:
            raise ValueError("mode must be 'text' or 'vision'")
        self.mode = mode
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    def chat_completion(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        return chat_completion_with_free_fallback(
            messages,
            mode=self.mode,
            temperature=self.temperature,
            timeout_seconds=self.timeout_seconds,
        )


def _build_targets(mode: str) -> list[ModelTarget]:
    if mode not in {"text", "vision"}:
        raise ValueError("mode must be 'text' or 'vision'")

    targets: list[ModelTarget] = []
    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    or_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    gem_key = os.getenv("GEMINI_API_KEY", "").strip()
    gem_url = os.getenv(
        "GEMINI_OPENAI_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    ).rstrip("/")
    gem_model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash").strip()

    gemini_targets: list[ModelTarget] = []
    if gem_key and gem_model:
        gemini_targets.append(ModelTarget("gemini", gem_url, gem_key, gem_model))

    or_targets: list[ModelTarget] = []
    if or_key:
        env_key = "OPENROUTER_VISION_MODELS" if mode == "vision" else "OPENROUTER_TEXT_MODELS"
        default_models = (
            "openrouter/free"
            if mode == "vision"
            else "meta/muse-ember-1.1:free,google/gemma-4-31b:free,openrouter/free"
        )
        for model in os.getenv(env_key, default_models).split(","):
            m = model.strip()
            if m:
                or_targets.append(ModelTarget("openrouter", or_url, or_key, m))

    if mode == "vision" and gemini_targets:
        targets.extend(gemini_targets)
        targets.extend(or_targets)
    else:
        targets.extend(or_targets)
        targets.extend(gemini_targets)

    return targets


def chat_completion_with_free_fallback(
    messages: list[dict[str, Any]],
    *,
    mode: str = "text",
    temperature: float = 0.1,
    timeout_seconds: float = 60.0,
) -> dict[str, Any]:
    targets = _build_targets(mode)
    if not targets:
        raise RuntimeError("No API keys configured (OPENROUTER_API_KEY or GEMINI_API_KEY).")

    errors: list[str] = []

    with httpx.Client(timeout=timeout_seconds) as client:
        for idx, target in enumerate(targets):
            headers = {
                "Authorization": f"Bearer {target.api_key}",
                "Content-Type": "application/json",
            }
            if target.provider == "openrouter":
                headers["X-Title"] = "Trading Intelligence Platform"

            payload = {
                "model": target.model,
                "messages": messages,
                "temperature": temperature,
            }

            for net_try in range(2):
                t0 = time.perf_counter()
                try:
                    resp = client.post(
                        f"{target.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

                    if resp.status_code == 429 or resp.status_code >= 500:
                        logger.warning(
                            "[LLM-Router] %s:%s HTTP %s (%sms) -> switching fallback",
                            target.provider, target.model, resp.status_code, elapsed_ms,
                        )
                        errors.append(
                            f"{target.provider}:{target.model} -> "
                            f"HTTP {resp.status_code}"
                        )
                        time.sleep(min(1.5 * (idx + 1), 4.0))
                        break

                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    logger.info(
                        "[LLM-Router] mode=%s provider=%s model=%s ok (%sms)",
                        mode, target.provider, target.model, elapsed_ms,
                    )
                    return {
                        "provider": target.provider,
                        "model": target.model,
                        "content": content,
                        "raw": data,
                    }
                except (httpx.ConnectError, httpx.TimeoutException) as exc:
                    logger.warning(
                        "[LLM-Router] %s:%s %s (try %d/2)",
                        target.provider, target.model, type(exc).__name__, net_try + 1,
                    )
                    if net_try == 0:
                        time.sleep(2.0)
                        continue
                    errors.append(f"{target.provider}:{target.model} -> {type(exc).__name__}")
                except Exception as exc:
                    logger.warning(
                        "[LLM-Router] %s:%s failed: %s",
                        target.provider, target.model, exc,
                    )
                    errors.append(f"{target.provider}:{target.model} -> {exc}")
                    break

    raise RuntimeError(f"All free models failed: {' | '.join(errors)}")
