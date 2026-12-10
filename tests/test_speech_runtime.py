import multiprocessing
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

    with pytest.raises(speech_runtime.InsufficientMemoryError, match="admission denied"):
        speech_runtime.get_whisper_model(
            "base",
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            parallel_workers=2,
            min_available_ram_mb=768,
        )
    assert calls == []


def _child_attempt_asr_slot(result_queue):
    try:
        speech_runtime.acquire_asr_slot(timeout_seconds=0.3)
    except speech_runtime.SpeechRecognitionBusyError:
        result_queue.put("busy")
    else:
        speech_runtime.release_asr_slot()
        result_queue.put("acquired")


def test_asr_slot_is_shared_across_processes():
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    speech_runtime.acquire_asr_slot(timeout_seconds=1)
    process = context.Process(target=_child_attempt_asr_slot, args=(result_queue,))
    try:
        process.start()
        assert result_queue.get(timeout=5) == "busy"
        process.join(timeout=5)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        speech_runtime.release_asr_slot()


def test_cached_model_still_obeys_current_memory_floor(monkeypatch):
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
        lambda: SimpleNamespace(available=4 * 1024 * 1024 * 1024),
    )
    speech_runtime.clear_whisper_model_cache()
    kwargs = {
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 4,
        "parallel_workers": 1,
        "min_available_ram_mb": 1536,
    }
    speech_runtime.get_whisper_model("base", **kwargs)
    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=512 * 1024 * 1024),
    )
    with pytest.raises(speech_runtime.InsufficientMemoryError, match="admission denied"):
        speech_runtime.get_whisper_model("base", **kwargs)
    assert len(calls) == 1
    speech_runtime.clear_whisper_model_cache()


def test_ensure_available_ram_reports_current_memory_and_fails_closed(monkeypatch):
    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=2 * 1024 * 1024 * 1024),
    )
    assert speech_runtime.ensure_available_ram(1536) == 2048

    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=512 * 1024 * 1024),
    )
    with pytest.raises(speech_runtime.InsufficientMemoryError, match="paused"):
        speech_runtime.ensure_available_ram(1536)


def test_model_cache_is_released_when_available_memory_falls_below_floor(monkeypatch):
    class FakeWhisperModel:
        def __init__(self, *args, **kwargs):
            pass

    fake_module = ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)
    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=4 * 1024 * 1024 * 1024),
    )
    speech_runtime.clear_whisper_model_cache()
    kwargs = {
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 4,
        "parallel_workers": 1,
    }
    model = speech_runtime.get_whisper_model("base", **kwargs)
    assert speech_runtime._MODEL is not None

    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=700 * 1024 * 1024),
    )
    assert speech_runtime.release_whisper_model_cache_if_memory_low(1536) is True
    assert speech_runtime._MODEL is None
    del model


def test_model_cache_is_retained_when_available_memory_is_healthy(monkeypatch):
    class FakeWhisperModel:
        def __init__(self, *args, **kwargs):
            pass

    fake_module = ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)
    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=4 * 1024 * 1024 * 1024),
    )
    speech_runtime.clear_whisper_model_cache()
    model = speech_runtime.get_whisper_model(
        "base",
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        parallel_workers=1,
    )

    assert speech_runtime.release_whisper_model_cache_if_memory_low(1536) is False
    assert speech_runtime._MODEL is not None
    assert speech_runtime._MODEL[1] is model
    speech_runtime.clear_whisper_model_cache()



@pytest.mark.parametrize(
    ("model_size", "expected_floor"),
    [
        ("tiny", 1024),
        ("base", 1536),
        ("small", 2048),
        ("medium", 3072),
        ("large-v3", 4096),
        ("large-v3-turbo", 3072),
    ],
)
def test_model_specific_ram_floor_is_never_lowered_by_configuration(
    model_size, expected_floor
):
    assert speech_runtime.effective_model_ram_floor(model_size, 512) == expected_floor
    assert speech_runtime.effective_model_ram_floor(model_size, 5000) == 5000


def test_tiny_model_admission_pauses_before_load_when_free_ram_is_below_floor(monkeypatch):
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
        lambda: SimpleNamespace(available=750 * 1024 * 1024),
    )
    speech_runtime.clear_whisper_model_cache()

    with pytest.raises(speech_runtime.InsufficientMemoryError, match="1024 MiB required"):
        speech_runtime.get_whisper_model(
            "tiny",
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            parallel_workers=1,
            min_available_ram_mb=512,
        )

    assert calls == []


def test_adaptive_profile_uses_model_specific_floor(monkeypatch):
    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=750 * 1024 * 1024),
    )

    profile = speech_runtime.low_memory_profile(
        requested_chunk_seconds=300,
        requested_workers=4,
        requested_min_available_ram_mb=512,
        model_size="tiny",
    )

    assert profile["chunk_seconds"] == 30
    assert profile["parallel_workers"] == 1
    assert profile["min_available_ram_mb"] == 1024
    assert profile["low_memory_mode"] is True
