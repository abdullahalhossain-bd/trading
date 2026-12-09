from trading_intelligence.video import memory


def test_available_memory_returns_non_negative_integer_or_none() -> None:
    result = memory.available_memory_mb()

    assert result is None or isinstance(result, int)
    assert result is None or result >= 0


def test_memory_admission_allows_sufficient_memory(monkeypatch) -> None:
    monkeypatch.setattr(memory, "available_memory_mb", lambda: 2048)

    assert memory.require_available_memory(1024) == 2048


def test_memory_admission_fails_before_model_load(monkeypatch) -> None:
    monkeypatch.setattr(memory, "available_memory_mb", lambda: 400)

    try:
        memory.require_available_memory(1024)
    except memory.InsufficientMemoryError as exc:
        assert "400 MiB available" in str(exc)
        assert "1024 MiB required" in str(exc)
    else:
        raise AssertionError("low available memory must prevent model initialization")


def test_memory_admission_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setattr(
        memory,
        "available_memory_mb",
        lambda: (_ for _ in ()).throw(AssertionError("must not inspect memory")),
    )

    assert memory.require_available_memory(0) is None
