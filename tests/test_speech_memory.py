import pytest

from trading_intelligence.video import memory


def test_available_memory_returns_non_negative_integer_or_none() -> None:
    result = memory.available_memory_mb()
    assert result is None or isinstance(result, int)
    assert result is None or result >= 0


def test_memory_admission_allows_sufficient_memory(monkeypatch) -> None:
    monkeypatch.setattr(memory, "available_memory_mb", lambda: 2048)
    assert memory.require_available_memory(1536) == 2048


def test_memory_admission_fails_when_below_threshold(monkeypatch) -> None:
    monkeypatch.setattr(memory, "available_memory_mb", lambda: 400)
    with pytest.raises(memory.InsufficientMemoryError, match="400 MiB available"):
        memory.require_available_memory(1536)


def test_memory_admission_can_be_disabled(monkeypatch) -> None:
    def unexpected_call():
        pytest.fail("memory inspection must be skipped when threshold is zero")

    monkeypatch.setattr(memory, "available_memory_mb", unexpected_call)
    assert memory.require_available_memory(0) is None


def test_memory_admission_rejects_negative_threshold() -> None:
    with pytest.raises(ValueError, match="minimum_mb"):
        memory.require_available_memory(-1)
