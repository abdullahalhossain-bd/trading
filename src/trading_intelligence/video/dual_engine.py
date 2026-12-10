"""Coordinate the English-capable Whisper pass and Hindi IndicConformer pass."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any

from trading_intelligence.video.language_detection import script_counts

INDIC_ENGINE = "ai4bharat_indicconformer_hi_ctc_int8"


def hindi_candidate_regions(segments: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Find time ranges where Whisper reports Hindi or emits Devanagari characters."""
    regions: list[tuple[int, int]] = []
    for segment in segments:
        start, end = segment.get("start_ms"), segment.get("end_ms")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        if start < 0 or end <= start:
            continue
        counts = script_counts(str(segment.get("text") or ""))
        devanagari_count = counts.get("devanagari", 0)
        total_letters = sum(counts.values())
        is_hindi = segment.get("language") == "hi" or (
            devanagari_count >= 3 and devanagari_count / max(total_letters, 1) >= 0.2
        )
        if is_hindi:
            regions.append((int(start), int(end)))
    return regions


def run_hindi_candidate_pass(
    audio_path: Any,
    whisper_segments: list[dict[str, Any]],
    *,
    enabled: bool,
    window_seconds: int = 30,
    transcriber: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the optional Hindi engine only where the first pass found Hindi candidates.

    Whisper remains the canonical multilingual transcript. IndicConformer output is
    retained as an independently timestamped Hindi candidate, never silently merged
    into or used to overwrite Whisper words because its timestamps are window-level
    and it exposes no confidence score.
    """
    if not enabled:
        return {"status": "disabled", "segments": [], "candidate_regions": []}
    regions = hindi_candidate_regions(whisper_segments)
    if not regions:
        return {"status": "skipped_no_hindi_regions", "segments": [], "candidate_regions": []}
    if transcriber is None:
        from trading_intelligence.video.indicconformer import transcribe_hindi

        transcriber = transcribe_hindi
    started_at = perf_counter()
    try:
        result = transcriber(
            audio_path,
            regions_ms=regions,
            window_seconds=window_seconds,
            num_threads=None,
        )
    except Exception as exc:
        from trading_intelligence.video.indicconformer import (
            IndicConformerInsufficientMemoryError,
            IndicConformerUnavailableError,
        )

        memory_runtime_error = isinstance(exc, RuntimeError) and any(
            token in str(exc).casefold()
            for token in ("out of memory", "bad_alloc", "mkl_malloc", "failed to allocate")
        )
        if (
            isinstance(
                exc,
                (
                    IndicConformerInsufficientMemoryError,
                    IndicConformerUnavailableError,
                    MemoryError,
                ),
            )
            or memory_runtime_error
        ):
            return {
                "status": "unavailable",
                "reason": str(exc),
                "elapsed_seconds": round(perf_counter() - started_at, 3),
                "segments": [],
                "candidate_regions": regions,
            }
        raise
    engine = result.get("engine", INDIC_ENGINE)
    segments = [
        {**segment, "engine": segment.get("engine", engine)}
        for segment in result.get("segments", [])
    ]
    return {
        "status": "completed" if segments else "completed_no_speech",
        "engine": engine,
        "window_seconds": result.get("window_seconds", window_seconds),
        "num_threads": result.get("num_threads"),
        "selected_windows": result.get("selected_windows"),
        "total_windows": result.get("total_windows"),
        "confidence_available": result.get("confidence_available", False),
        "timestamp_precision": result.get("timestamp_precision", "window-level"),
        "elapsed_seconds": round(perf_counter() - started_at, 3),
        "candidate_regions": regions,
        "segments": segments,
        "transcript_text": result.get("transcript_text", ""),
    }
