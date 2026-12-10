from __future__ import annotations

import gc
import threading
from typing import Any

import psutil

from trading_intelligence.video.speech import (
    SpeechRecognitionError,
    SpeechRecognitionUnavailableError,
)

_MODEL_LOCK = threading.Lock()
_ADMISSION = threading.BoundedSemaphore(1)
_MODEL: tuple[tuple[Any, ...], Any] | None = None


def acquire_asr_slot(timeout_seconds: float = 60) -> None:
    if not _ADMISSION.acquire(timeout=timeout_seconds):
        raise SpeechRecognitionError("ASR admission timed out waiting for the bounded worker slot.")


def release_asr_slot() -> None:
    _ADMISSION.release()


def get_whisper_model(
    model_size: str,
    *,
    device: str,
    compute_type: str,
    cpu_threads: int,
    parallel_workers: int,
    min_available_ram_mb: int = 768,
) -> Any:
    global _MODEL
    key = (model_size, device, compute_type, cpu_threads, parallel_workers)
    with _MODEL_LOCK:
        if _MODEL is not None and _MODEL[0] == key:
            return _MODEL[1]
        _MODEL = None
        gc.collect()
        available_mb = psutil.virtual_memory().available / (1024 * 1024)
        if available_mb < min_available_ram_mb:
            raise SpeechRecognitionError(
                f"ASR admission denied: {available_mb:.0f} MiB RAM available; "
                f"{min_available_ram_mb} MiB required."
            )
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise SpeechRecognitionUnavailableError(
                'Speech dependencies are missing. Install with: pip install -e ".[speech]"'
            ) from exc
        model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            num_workers=parallel_workers,
        )
        _MODEL = (key, model)
        return model


def clear_whisper_model_cache() -> None:
    global _MODEL
    with _MODEL_LOCK:
        _MODEL = None
        gc.collect()
