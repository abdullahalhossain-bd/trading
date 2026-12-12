import builtins
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from trading_intelligence.video import audio, speech


@pytest.fixture(autouse=True)
def reset_whisper_model_cache(monkeypatch):
    from types import SimpleNamespace

    from trading_intelligence.video import speech_runtime

    speech_runtime.clear_whisper_model_cache()
    import numpy as np

    monkeypatch.setattr(
        speech,
        "_decode_audio",
        lambda _path: np.ones(30 * 16000, dtype=np.float32),
    )
    monkeypatch.setattr(
        speech,
        "_window_probabilities",
        lambda _model, _window: {"en": 1.0},
    )
    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=8 * 1024 * 1024 * 1024),
    )
    yield
    speech_runtime.clear_whisper_model_cache()


def test_transcribe_audio_returns_timestamped_segments(monkeypatch, tmp_path: Path) -> None:
    class FakeWord:
        start = 1.4
        end = 1.8
        word = " Buy"
        probability = 0.98

    class FakeSegment:
        start = 1.25
        end = 2.75
        text = " Buy gold "
        avg_logprob = -0.2
        no_speech_prob = 0.01
        words = [FakeWord()]

    class FakeModel:
        def __init__(self, model_size, device, compute_type, **kwargs):
            assert (model_size, device, compute_type) == ("base", "cpu", "int8")
            assert kwargs == {"cpu_threads": 6, "num_workers": 2}

        def transcribe(self, audio_path, **kwargs):
            assert kwargs["vad_filter"] is True
            assert kwargs["beam_size"] == 1
            assert "XAUUSD" in kwargs["initial_prompt"]
            assert kwargs["condition_on_previous_text"] is False
            assert kwargs["word_timestamps"] is True
            return iter([FakeSegment()]), SimpleNamespace(language="hi", language_probability=0.96)

    chunks = [tmp_path / "chunk_00000.wav", tmp_path / "chunk_00001.wav"]
    monkeypatch.setattr(speech, "_split_audio", lambda *args: chunks)
    monkeypatch.setattr(
        speech,
        "_window_probabilities",
        lambda _model, _window: {"hi": 0.96, "en": 0.04},
    )
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))

    result = speech.transcribe_audio(
        tmp_path / "audio.wav",
        model_size="base",
        chunk_seconds=300,
        beam_size=1,
        parallel_workers=2,
        language_hints=("hi",),
        language_window_seconds=0,
    )

    assert result["language"] == "hi"
    assert result["language_probability"] == 1.0
    assert result["segments"][0]["start_ms"] == 1250
    assert result["segments"][0]["end_ms"] == 2750
    assert result["segments"][0]["text"] == "Buy gold"
    assert result["segments"][0]["words"] == [
        {
            "start_ms": 1400,
            "end_ms": 1800,
            "text": "Buy",
            "probability": 0.98,
            "language": "hi",
            "chunk_index": 0,
            "timestamp_basis": "video_playback_time",
        }
    ]
    assert result["word_timestamps"] is True
    assert result["segments"][1]["start_ms"] == 301250
    assert result["segments"][1]["end_ms"] == 302750
    assert result["segments"][1]["language"] == "hi"
    assert result["segments"][1]["chunk_index"] == 1
    assert len(result["chunk_languages"]) == 2
    assert result["parallel_workers"] == 2
    assert set(result["performance"]) == {
        "chunking_seconds",
        "model_load_seconds",
        "inference_seconds",
        "total_seconds",
    }
    assert result["performance"]["total_seconds"] >= result["performance"]["inference_seconds"]


def test_adaptive_chunk_preserves_word_timestamp_source_offset(monkeypatch, tmp_path: Path) -> None:
    import numpy as np

    monkeypatch.setattr(speech, "_decode_audio", lambda _path: np.ones(25 * 16000))
    monkeypatch.setattr(speech, "_window_ranges", lambda _audio, _seconds: [(0, 25 * 16000)])
    monkeypatch.setattr(speech, "_loudest_windows", lambda audio, _count: [audio])
    monkeypatch.setattr(speech, "_window_probabilities", lambda *_args: {"bn": 1.0})

    class FakeWord:
        start = 0.75
        end = 1.0
        word = " gold "
        probability = 0.97

    class FakeSegment:
        start = 0.5
        end = 1.5
        text = " gold "
        avg_logprob = -0.1
        no_speech_prob = 0.0
        words = [FakeWord()]

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            assert kwargs["word_timestamps"] is True
            return iter([FakeSegment()]), SimpleNamespace(
                language="bn", language_probability=0.99
            )

    result = speech._transcribe_chunk_adaptive(
        FakeModel(),
        tmp_path / "chunk.wav",
        0,
        300,
        beam_size=1,
        vad_filter=True,
        prompt_mode="trading",
        min_available_ram_mb=512,
        chunk_start_seconds=12.5,
        file_language="bn",
        file_language_probability=0.99,
        hints=("bn", "hi"),
        window_seconds=20,
        switch_threshold=0.7,
        word_timestamps=True,
    )

    assert result["segments"][0]["words"][0]["start_ms"] == 13250
    assert result["segments"][0]["words"][0]["end_ms"] == 13500
    assert result["segments"][0]["words"][0]["text"] == "gold"


def test_transcribe_audio_resumes_completed_chunks(monkeypatch, tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"stable audio fixture")
    checkpoint_dir = tmp_path / "checkpoints"
    chunks = [tmp_path / "chunk_00000.wav", tmp_path / "chunk_00001.wav"]
    for chunk_path in chunks:
        chunk_path.write_bytes(b"chunk fixture")
    (checkpoint_dir / "audio_chunks").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        audio,
        "extract_audio_chunks",
        lambda *args, **kwargs: {"chunks": [{"path": str(path)} for path in chunks]},
    )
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
    first = speech.transcribe_audio(
        audio_path,
        checkpoint_dir=checkpoint_dir,
        language_hints=("en",),
        language_window_seconds=0,
    )
    assert len(calls) == 2
    assert len(first["segments"]) == 2

    # A complete resume must not even instantiate WhisperModel.
    def forbidden_whisper(*args, **kwargs):
        pytest.fail("WhisperModel must not be instantiated when every chunk is checkpointed")

    monkeypatch.setitem(
        sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=forbidden_whisper)
    )
    resumed = speech.transcribe_audio(
        audio_path,
        checkpoint_dir=checkpoint_dir,
        language_hints=("en",),
        language_window_seconds=0,
    )

    assert resumed["segments"] == first["segments"]
    assert resumed["chunk_languages"] == first["chunk_languages"]
    assert resumed["language"] == first["language"]


def test_transcribe_audio_reports_missing_optional_dependency(monkeypatch, tmp_path: Path) -> None:
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "faster_whisper":
            raise ImportError("not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(speech, "_split_audio", lambda *args: [tmp_path / "chunk.wav"])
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


def test_transcribe_audio_rejects_unsafe_parallel_worker_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="parallel_workers"):
        speech.transcribe_audio(tmp_path / "audio.wav", parallel_workers=13)


def test_transcribe_audio_runs_independent_chunks_concurrently(monkeypatch, tmp_path: Path) -> None:
    import threading

    barrier = threading.Barrier(2)

    class FakeSegment:
        start = 0.0
        end = 1.0
        text = "gold"
        avg_logprob = -0.1
        no_speech_prob = 0.0

    class FakeModel:
        def __init__(self, *args, **kwargs):
            assert kwargs["num_workers"] == 2

        def transcribe(self, audio_path, **kwargs):
            barrier.wait(timeout=2)
            return iter([FakeSegment()]), SimpleNamespace(language="en", language_probability=0.99)

    chunks = [tmp_path / "chunk_00000.wav", tmp_path / "chunk_00001.wav"]
    monkeypatch.setattr(speech, "_split_audio", lambda *args: chunks)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))

    progress_events = []
    result = speech.transcribe_audio(
        tmp_path / "audio.wav",
        chunk_seconds=300,
        parallel_workers=2,
        progress_callback=progress_events.append,
    )

    assert [segment["chunk_index"] for segment in result["segments"]] == [0, 1]
    assert progress_events[0]["total_chunks"] == 2
    assert progress_events[-1]["completed_chunks"] == 2
    assert progress_events[-1]["progress_percent"] == 100


def test_transcribe_audio_resumes_only_missing_checkpointed_chunks(monkeypatch, tmp_path: Path):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"stable audio fixture")
    checkpoint_dir = tmp_path / "checkpoints"
    chunks = [tmp_path / "chunk_00000.wav", tmp_path / "chunk_00001.wav"]
    for chunk_path in chunks:
        chunk_path.write_bytes(b"chunk fixture")
    (checkpoint_dir / "audio_chunks").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        audio,
        "extract_audio_chunks",
        lambda *args, **kwargs: {"chunks": [{"path": str(path)} for path in chunks]},
    )
    calls = []

    class FakeSegment:
        start = 0.1
        end = 0.8
        text = "hello"
        avg_logprob = -0.2
        no_speech_prob = 0.0

    class FailingModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, path, **kwargs):
            calls.append(Path(path).name)
            if Path(path).name == chunks[1].name:
                import time

                time.sleep(0.1)
                raise RuntimeError("simulated worker interruption")
            return iter([FakeSegment()]), SimpleNamespace(language="en", language_probability=0.99)

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FailingModel))
    with pytest.raises(speech.SpeechRecognitionError, match="simulated worker interruption"):
        speech.transcribe_audio(
            audio_path,
            checkpoint_dir=checkpoint_dir,
            language_hints=("en",),
            language_window_seconds=0,
        )
    assert (checkpoint_dir / "audio_chunks").is_dir()
    checkpoint_files = list(checkpoint_dir.rglob("chunk_00000.json"))
    assert len(checkpoint_files) == 1

    speech_runtime = __import__(
        "trading_intelligence.video.speech_runtime", fromlist=["clear_whisper_model_cache"]
    )
    speech_runtime.clear_whisper_model_cache()
    calls.clear()

    class RecoveryModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, path, **kwargs):
            calls.append(Path(path).name)
            return iter([FakeSegment()]), SimpleNamespace(language="en", language_probability=0.99)

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=RecoveryModel))
    recovered = speech.transcribe_audio(
        audio_path,
        checkpoint_dir=checkpoint_dir,
        language_hints=("en",),
        language_window_seconds=0,
    )
    assert calls == [chunks[1].name]
    assert len(recovered["segments"]) == 2


def test_transcribe_audio_does_not_queue_all_chunks_after_failure(monkeypatch, tmp_path: Path):
    from trading_intelligence.video import speech_runtime

    chunks = [tmp_path / f"chunk_{index:05d}.wav" for index in range(3)]
    calls = []

    class FailingModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio_path, **kwargs):
            calls.append(Path(audio_path).name)
            raise RuntimeError("stop after first chunk")

    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=4 * 1024 * 1024 * 1024),
    )
    monkeypatch.setattr(speech, "_split_audio", lambda *args: chunks)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FailingModel))

    with pytest.raises(speech.SpeechRecognitionError, match="stop after first chunk"):
        speech.transcribe_audio(
            tmp_path / "audio.wav",
            chunk_seconds=300,
            parallel_workers=1,
            language_hints=("en",),
            language_window_seconds=0,
        )

    assert calls == [chunks[0].name]


def test_transcribe_audio_classifies_mkl_allocation_failure_as_memory_pressure(
    monkeypatch, tmp_path: Path
):
    from trading_intelligence.video import speech_runtime

    class FailingModel:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("mkl_malloc: failed to allocate memory")

    monkeypatch.setattr(
        speech_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=4 * 1024 * 1024 * 1024),
    )
    monkeypatch.setattr(speech, "_split_audio", lambda *args: [tmp_path / "chunk_00000.wav"])
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FailingModel))

    with pytest.raises(speech.InsufficientMemoryError, match="could not allocate"):
        speech.transcribe_audio(tmp_path / "audio.wav", parallel_workers=1)

    # The host-wide lock must be released even when model initialization fails.
    speech_runtime.acquire_asr_slot(timeout_seconds=1)
    speech_runtime.release_asr_slot()


def test_transcribe_audio_releases_native_model_when_memory_drops(monkeypatch, tmp_path: Path):
    import weakref

    from trading_intelligence.video import speech_runtime

    class FakeSegment:
        start = 0.0
        end = 1.0
        text = "gold"
        avg_logprob = -0.1
        no_speech_prob = 0.0

    model_refs = []

    class FakeModel:
        def __init__(self, *args, **kwargs):
            model_refs.append(weakref.ref(self))

        def transcribe(self, audio_path, **kwargs):
            return iter([FakeSegment()]), SimpleNamespace(language="en", language_probability=0.99)

    memory_samples = iter(
        [
            SimpleNamespace(available=4 * 1024 * 1024 * 1024),
            SimpleNamespace(available=4 * 1024 * 1024 * 1024),
            SimpleNamespace(available=700 * 1024 * 1024),
        ]
    )
    monkeypatch.setattr(speech_runtime.psutil, "virtual_memory", lambda: next(memory_samples))
    monkeypatch.setattr(speech, "_split_audio", lambda *args: [tmp_path / "chunk_00000.wav"])
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))

    result = speech.transcribe_audio(
        tmp_path / "audio.wav",
        chunk_seconds=300,
        parallel_workers=1,
        min_available_ram_mb=1536,
        language_hints=("en",),
    )

    assert len(result["segments"]) == 1
    assert model_refs[0]() is None
    assert speech_runtime._MODEL is None


def test_transcribe_audio_maps_overlapped_chunk_to_source_offset(monkeypatch, tmp_path: Path):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"stable audio fixture")
    checkpoint_dir = tmp_path / "checkpoints"
    chunk_path = tmp_path / "overlap_chunk.wav"
    chunk_path.write_bytes(b"chunk fixture")
    (checkpoint_dir / "audio_chunks").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(
        audio,
        "extract_audio_chunks",
        lambda *args, **kwargs: {"chunks": [{"path": str(chunk_path), "start_seconds": 299.75}]},
    )

    class FakeSegment:
        start = 0.5
        end = 1.0
        text = "boundary phrase"
        avg_logprob = -0.1
        no_speech_prob = 0.0

    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, path, **kwargs):
            return iter([FakeSegment()]), SimpleNamespace(language="en", language_probability=0.99)

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))

    result = speech.transcribe_audio(audio_path, checkpoint_dir=checkpoint_dir)

    assert result["segments"][0]["start_ms"] == 300250
    assert result["segments"][0]["end_ms"] == 300750
