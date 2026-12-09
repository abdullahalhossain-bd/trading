import builtins
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from trading_intelligence.video import speech


def test_transcribe_audio_returns_timestamped_segments(monkeypatch, tmp_path: Path) -> None:
    class FakeSegment:
        start = 1.25
        end = 2.75
        text = " Buy gold "
        avg_logprob = -0.2
        no_speech_prob = 0.01

    class FakeModel:
        def __init__(self, model_size, device, compute_type, **kwargs):
            assert (model_size, device, compute_type) == ("base", "cpu", "int8")
            assert kwargs == {"cpu_threads": 6, "num_workers": 1}

        def transcribe(self, audio_path, **kwargs):
            assert kwargs["vad_filter"] is True
            assert kwargs["beam_size"] == 1
            assert "XAUUSD" in kwargs["initial_prompt"]
            assert kwargs["condition_on_previous_text"] is False
            return iter([FakeSegment()]), SimpleNamespace(language="hi", language_probability=0.96)

    chunks = [tmp_path / "chunk_00000.wav", tmp_path / "chunk_00001.wav"]
    monkeypatch.setattr(speech, "_split_audio", lambda *args: chunks)
    monkeypatch.setattr(speech, "require_available_memory", lambda minimum_mb: 4096)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))

    result = speech.transcribe_audio(tmp_path / "audio.wav", chunk_seconds=300)

    assert result["language"] == "hi"
    assert result["language_probability"] == 0.96
    assert result["segments"][0]["start_ms"] == 1250
    assert result["segments"][0]["end_ms"] == 2750
    assert result["segments"][0]["text"] == "Buy gold"
    assert result["segments"][1]["start_ms"] == 301250
    assert result["segments"][1]["end_ms"] == 302750
    assert result["segments"][1]["language"] == "hi"
    assert result["segments"][1]["chunk_index"] == 1
    assert len(result["chunk_languages"]) == 2


def test_transcribe_audio_resumes_completed_chunks(monkeypatch, tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"stable audio fixture")
    checkpoint_dir = tmp_path / "checkpoints"
    chunks = [tmp_path / "chunk_00000.wav", tmp_path / "chunk_00001.wav"]
    monkeypatch.setattr(speech, "_split_audio", lambda *args: chunks)
    monkeypatch.setattr(speech, "require_available_memory", lambda minimum_mb: 4096)
    calls = []

    class FakeSegment:
        start = 0.5
        end = 1.0
        text = "gold"
        avg_logprob = -0.1
        no_speech_prob = 0.0

    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio_path, **kwargs):
            calls.append(audio_path)
            return iter([FakeSegment()]), SimpleNamespace(language="en", language_probability=0.99)

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))
    first = speech.transcribe_audio(audio_path, checkpoint_dir=checkpoint_dir)
    assert len(calls) == 2
    assert len(first["segments"]) == 2

    def forbidden_whisper(*args, **kwargs):
        pytest.fail("WhisperModel must not be instantiated when all chunks are checkpointed")

    monkeypatch.setitem(
        sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=forbidden_whisper)
    )
    resumed = speech.transcribe_audio(audio_path, checkpoint_dir=checkpoint_dir)
    assert resumed == first


def test_transcribe_audio_reports_missing_optional_dependency(monkeypatch, tmp_path: Path) -> None:
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "faster_whisper":
            raise ImportError("not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(speech.SpeechRecognitionUnavailableError, match="pip install -e"):
        speech.transcribe_audio(tmp_path / "audio.wav")


def test_transcribe_audio_rejects_unknown_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="model_size"):
        speech.transcribe_audio(tmp_path / "audio.wav", model_size="unknown")


def test_transcribe_audio_rejects_unsafe_chunk_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="chunk_seconds"):
        speech.transcribe_audio(tmp_path / "audio.wav", chunk_seconds=10)


def test_transcribe_audio_rejects_unsafe_beam_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="beam_size"):
        speech.transcribe_audio(tmp_path / "audio.wav", beam_size=0)


def test_transcribe_audio_rejects_unsafe_cpu_threads(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cpu_threads"):
        speech.transcribe_audio(tmp_path / "audio.wav", cpu_threads=0)


def test_transcribe_audio_rejects_low_memory_before_model_load(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(speech, "_split_audio", lambda *args: [tmp_path / "chunk_00000.wav"])

    def reject_memory(minimum_mb):
        raise speech.InsufficientMemoryError("400 MiB available, 1536 MiB required")

    monkeypatch.setattr(speech, "require_available_memory", reject_memory)

    def forbidden_model(*args, **kwargs):
        pytest.fail("WhisperModel must not load after memory admission rejects the job")

    monkeypatch.setitem(
        sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=forbidden_model)
    )
    with pytest.raises(speech.InsufficientMemoryError, match="400 MiB available"):
        speech.transcribe_audio(tmp_path / "audio.wav")


def test_transcribe_audio_rejects_second_concurrent_job(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(speech, "_split_audio", lambda *args: [tmp_path / "chunk_00000.wav"])
    monkeypatch.setattr(speech, "require_available_memory", lambda minimum_mb: 4096)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=object))
    assert speech._ASR_MODEL_LOCK.acquire(blocking=False)
    try:
        with pytest.raises(speech.SpeechRecognitionBusyError, match="already running"):
            speech.transcribe_audio(tmp_path / "audio.wav")
    finally:
        speech._ASR_MODEL_LOCK.release()



def test_process_lock_rejects_second_file_handle_and_releases(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        speech, "_ASR_PROCESS_LOCK_PATH", tmp_path / "asr-process.lock"
    )
    first = speech._acquire_process_lock()
    try:
        with pytest.raises(OSError):
            speech._acquire_process_lock()
    finally:
        speech._release_process_lock(first)

    second = speech._acquire_process_lock()
    speech._release_process_lock(second)
