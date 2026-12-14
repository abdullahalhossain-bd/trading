from __future__ import annotations

from typing import Any

import httpx
import pytest

from trading_intelligence.core import free_llm_router


class FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                "request failed",
                request=httpx.Request("POST", "https://example.test"),
                response=httpx.Response(self.status_code),
            )

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeClient:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = iter(responses)
        self.calls: list[dict[str, Any]] = []

    def __enter__(self) -> FakeClient:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return next(self.responses)


def test_build_targets_orders_openrouter_then_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")
    monkeypatch.setenv("OPENROUTER_TEXT_MODELS", "model-a:free, model-b:free")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)

    targets = free_llm_router._build_targets("text")

    assert [target.model for target in targets] == [
        "model-a:free",
        "model-b:free",
        "gemini-2.5-flash",
    ]
    assert [target.provider for target in targets] == [
        "openrouter",
        "openrouter",
        "gemini",
    ]


def test_falls_back_after_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")
    monkeypatch.setenv("OPENROUTER_TEXT_MODELS", "limited:free,working:free")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fake = FakeClient(
        [
            FakeResponse(429),
            FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]}),
        ]
    )
    monkeypatch.setattr(free_llm_router.httpx, "Client", lambda **_kwargs: fake)
    monkeypatch.setattr(free_llm_router.time, "sleep", lambda _seconds: None)

    result = free_llm_router.chat_completion_with_free_fallback(
        [{"role": "user", "content": "hello"}]
    )

    assert result["provider"] == "openrouter"
    assert result["model"] == "working:free"
    assert result["content"] == "ok"
    assert len(fake.calls) == 2


def test_gemini_is_last_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")
    monkeypatch.setenv("OPENROUTER_TEXT_MODELS", "broken:free")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")
    fake = FakeClient(
        [
            FakeResponse(503),
            FakeResponse(200, {"choices": [{"message": {"content": "gemini ok"}}]}),
        ]
    )
    monkeypatch.setattr(free_llm_router.httpx, "Client", lambda **_kwargs: fake)
    monkeypatch.setattr(free_llm_router.time, "sleep", lambda _seconds: None)

    result = free_llm_router.chat_completion_with_free_fallback(
        [{"role": "user", "content": "hello"}]
    )

    assert result["provider"] == "gemini"
    assert result["content"] == "gemini ok"
    assert fake.calls[-1]["url"].endswith("/chat/completions")


def test_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="mode"):
        free_llm_router._build_targets("audio")


def test_fails_clearly_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="No API keys"):
        free_llm_router.chat_completion_with_free_fallback(
            [{"role": "user", "content": "hello"}]
        )
