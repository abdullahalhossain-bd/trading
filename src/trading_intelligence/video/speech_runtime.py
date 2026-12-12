from __future__ import annotations

import gc
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from trading_intelligence.video.speech import (
    InsufficientMemoryError,
    SpeechRecognitionBusyError,
    SpeechRecognitionUnavailableError,
)

_MODEL_LOCK = threading.Lock()
_ADMISSION = threading.BoundedSemaphore(1)
_MODEL: tuple[tuple[Any, ...], Any] | None = None
_PROCESS_LOCK_PATH = Path(tempfile.gettempdir()) / "trading_intelligence_asr.lock"
_PROCESS_LOCK_HANDLE: Any | None = None
DEFAULT_MIN_AVAILABLE_RAM_MB = int(os.getenv("TIP_ASR_MIN_AVAILABLE_RAM_MB", "512"))
# Conservative free-RAM reserves before loading a CPU INT8 model. These are
# admission thresholds, not estimates of model-file size; they leave room for
# Python, decoded audio, CTranslate2 workspaces, and the operating system.
MODEL_MIN_AVAILABLE_RAM_MB = {
    "tiny": 1024,
    "base": 1536,
    "small": 2048,
    "medium": 3072,
    "large-v2": 4096,
    "large-v3": 4096,
    "large-v3-turbo": 3072,
}


def minimum_model_ram_mb(model_size: str) -> int:
    """Return the conservative host-RAM reserve required before loading a model."""
    try:
        return MODEL_MIN_AVAILABLE_RAM_MB[model_size]
    except KeyError as exc:
        raise ValueError(f"Unsupported ASR model size: {model_size}") from exc


def effective_model_ram_floor(model_size: str, configured_floor_mb: int) -> int:
    """Never let a low configured reserve bypass the model-specific admission floor."""
    if configured_floor_mb < 256:
        raise ValueError("min_available_ram_mb must be at least 256.")
    return max(configured_floor_mb, minimum_model_ram_mb(model_size))


def _try_lock_file(handle: Any) -> None:
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(handle: Any) -> None:
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def acquire_asr_slot(timeout_seconds: float = 60) -> None:
    """Acquire one ASR slot across both threads and processes on this host.

    The OS releases the file lock if the owning process exits unexpectedly, so
    a crashed worker cannot leave a permanently stale lock file.
    """
    global _PROCESS_LOCK_HANDLE
    if timeout_seconds < 0:
        raise ValueError("timeout_seconds must be >= 0")
    if not _ADMISSION.acquire(timeout=timeout_seconds):
        raise SpeechRecognitionBusyError(
            "ASR admission timed out waiting for another local transcription job."
        )

    handle = None
    try:
        _PROCESS_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        handle = _PROCESS_LOCK_PATH.open("a+b")
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()

        deadline = time.monotonic() + timeout_seconds
        while True:
            try:
                _try_lock_file(handle)
                _PROCESS_LOCK_HANDLE = handle
                return
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise SpeechRecognitionBusyError(
                        "ASR is already running in another process on this computer."
                    ) from exc
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
    except Exception:
        if handle is not None:
            handle.close()
        _ADMISSION.release()
        raise


def release_asr_slot() -> None:
    """Release the host-wide ASR lock and the in-process admission slot."""
    global _PROCESS_LOCK_HANDLE
    handle, _PROCESS_LOCK_HANDLE = _PROCESS_LOCK_HANDLE, None
    try:
        if handle is not None:
            try:
                _unlock_file(handle)
            finally:
                handle.close()
    finally:
        _ADMISSION.release()


def ensure_available_ram(min_available_ram_mb: int) -> int:
    """Fail closed before inference when the configured RAM reserve is unavailable."""
    if min_available_ram_mb < 256:
        raise ValueError("min_available_ram_mb must be at least 256.")
    available_mb = int(psutil.virtual_memory().available // (1024 * 1024))
    if available_mb < min_available_ram_mb:
        raise InsufficientMemoryError(
            f"ASR paused before the next chunk: {available_mb} MiB RAM available; "
            f"{min_available_ram_mb} MiB required. Completed checkpoints are preserved."
        )
    return available_mb


def low_memory_profile(
    *,
    requested_chunk_seconds: int,
    requested_workers: int,
    requested_min_available_ram_mb: int = DEFAULT_MIN_AVAILABLE_RAM_MB,
    model_size: str | None = None,
) -> dict[str, int | bool]:
    """Choose conservative ASR settings from current host-available memory."""
    available_mb = int(psutil.virtual_memory().available // (1024 * 1024))
    if available_mb < 1024:
        chunk_seconds = min(requested_chunk_seconds, 30)
        workers = 1
        profile_floor = min(requested_min_available_ram_mb, 512)
        low_memory_mode = True
    elif available_mb < 2048:
        chunk_seconds = min(requested_chunk_seconds, 60)
        workers = 1
        profile_floor = min(requested_min_available_ram_mb, 768)
        low_memory_mode = True
    else:
        chunk_seconds = requested_chunk_seconds
        workers = requested_workers
        profile_floor = requested_min_available_ram_mb
        low_memory_mode = False

    return {
        "available_ram_mb": available_mb,
        "chunk_seconds": chunk_seconds,
        "parallel_workers": workers,
        "min_available_ram_mb": (
            max(profile_floor, minimum_model_ram_mb(model_size))
            if model_size is not None
            else profile_floor
        ),
        "low_memory_mode": low_memory_mode,
    }


def get_whisper_model(
    model_size: str,
    *,
    device: str,
    compute_type: str,
    cpu_threads: int,
    parallel_workers: int,
    min_available_ram_mb: int = DEFAULT_MIN_AVAILABLE_RAM_MB,
) -> Any:
    global _MODEL
    min_available_ram_mb = effective_model_ram_floor(model_size, min_available_ram_mb)
    key = (model_size, device, compute_type, cpu_threads, parallel_workers)
    with _MODEL_LOCK:
        try:
            ensure_available_ram(min_available_ram_mb)
        except InsufficientMemoryError as exc:
            raise InsufficientMemoryError(f"ASR admission denied: {exc}") from exc
        if _MODEL is not None and _MODEL[0] == key:
            return _MODEL[1]
        _MODEL = None
        gc.collect()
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


def release_whisper_model_cache_if_memory_low(min_available_ram_mb: int) -> bool:
    """Drop the cached native model when the host falls below its RAM safety floor.

    Keeps the warm cache during healthy periods, but avoids retaining a large
    CTranslate2 allocation after a job when the machine is under memory pressure.
    """
    with _MODEL_LOCK:
        cached_model_size = _MODEL[0][0] if _MODEL is not None else None
    required_floor = (
        effective_model_ram_floor(cached_model_size, min_available_ram_mb)
        if cached_model_size is not None
        else min_available_ram_mb
    )
    try:
        ensure_available_ram(required_floor)
    except InsufficientMemoryError:
        clear_whisper_model_cache()
        return True
    return False


def clear_whisper_model_cache() -> None:
    global _MODEL
    with _MODEL_LOCK:
        _MODEL = None
        gc.collect()
