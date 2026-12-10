import sys
from types import ModuleType, SimpleNamespace

import pytest

from trading_intelligence.video import speech_runtime


def test_whisper_model_is_reused_for_identical_worker_configuration(monkeypatch):
    calls = []

    class FakeWhisperModel:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

    fake_module = ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)
    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=8 * 1024 * 1024 * 1024),
    )
    speech_runtime.clear_whisper_model_cache()

    first = speech_runtime.get_whisper_model(
        "base", device="cpu", compute_type="int8", cpu_threads=4, parallel_workers=2
    )
    second = speech_runtime.get_whisper_model(
        "base", device="cpu", compute_type="int8", cpu_threads=4, parallel_workers=2
    )

    assert first is second
    assert len(calls) == 1
    speech_runtime.clear_whisper_model_cache()


def test_whisper_model_rejects_low_available_memory(monkeypatch):
    calls = []

    class FakeWhisperModel:
        def __init__(self, *args, **kwargs):
            calls.append(args)

    fake_module = ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)
    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=128 * 1024 * 1024),
    )
    speech_runtime.clear_whisper_model_cache()

    with pytest.raises(speech_runtime.SpeechRecognitionError, match="admission denied"):
        speech_runtime.get_whisper_model(
            "base",
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            parallel_workers=2,
            min_available_ram_mb=768,
        )
    assert calls == []
