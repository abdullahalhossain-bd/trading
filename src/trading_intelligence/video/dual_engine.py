"""Coordinate the English-capable Whisper pass and Hindi IndicConformer pass."""

from __future__ import annotations

import unicodedata
from collections import Counter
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


def _union_duration_ms(intervals: list[tuple[int, int]]) -> int:
    """Return covered duration without double-counting overlapping intervals."""
    if not intervals:
        return 0
    ordered = sorted(intervals)
    start, end = ordered[0]
    total = 0
    for next_start, next_end in ordered[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return total + end - start


def _lexical_tokens(text: str) -> list[str]:
    """Extract Unicode word tokens while preserving Indic combining marks."""
    tokens: list[str] = []
    current: list[str] = []
    for character in text.casefold():
        if character.isalnum() or unicodedata.category(character).startswith("M"):
            current.append(character)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def build_hindi_alignment_review(
    whisper_segments: list[dict[str, Any]],
    hindi_segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pair each Hindi window with intersecting Whisper segments for human review.

    The lexical overlap is an inspection aid only. It is not an ASR confidence score,
    and this function deliberately never chooses or merges one engine's wording.
    All timestamps are relative to the same extracted-audio timeline.
    """
    reviews: list[dict[str, Any]] = []
    for hindi_index, hindi in enumerate(hindi_segments):
        start, end = hindi.get("start_ms"), hindi.get("end_ms")
        if (
            not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
            or start < 0
            or end <= start
        ):
            reviews.append(
                {
                    "hindi_segment_index": hindi_index,
                    "status": "invalid_hindi_timestamp",
                    "review_required": True,
                    "automatic_merge": False,
                }
            )
            continue

        matches: list[tuple[int, dict[str, Any], int, int]] = []
        for whisper_index, whisper in enumerate(whisper_segments):
            whisper_start = whisper.get("start_ms")
            whisper_end = whisper.get("end_ms")
            if (
                not isinstance(whisper_start, (int, float))
                or not isinstance(whisper_end, (int, float))
                or whisper_end <= whisper_start
            ):
                continue
            overlap_start = max(int(start), int(whisper_start))
            overlap_end = min(int(end), int(whisper_end))
            if overlap_end > overlap_start:
                matches.append((whisper_index, whisper, overlap_start, overlap_end))

        matches.sort(key=lambda item: (item[2], item[3], item[0]))
        whisper_text = " ".join(
            str(item[1].get("display_text") or item[1].get("text") or "").strip()
            for item in matches
        ).strip()
        hindi_text = str(hindi.get("display_text") or hindi.get("text") or "").strip()
        whisper_tokens = _lexical_tokens(whisper_text)
        hindi_tokens = _lexical_tokens(hindi_text)
        whisper_counts = Counter(whisper_tokens)
        hindi_counts = Counter(hindi_tokens)
        shared_count = sum((whisper_counts & hindi_counts).values())
        precision = shared_count / len(hindi_tokens) if hindi_tokens else 0.0
        recall = shared_count / len(whisper_tokens) if whisper_tokens else 0.0
        lexical_f1 = (
            round(2 * precision * recall / (precision + recall), 4)
            if precision + recall
            else None
        )
        covered_ms = _union_duration_ms([(item[2], item[3]) for item in matches])
        window_ms = int(end) - int(start)
        reviews.append(
            {
                "hindi_segment_index": hindi_index,
                "status": "matched_for_review" if matches else "no_whisper_overlap",
                "start_ms": int(start),
                "end_ms": int(end),
                "hindi_text": hindi_text,
                "whisper_text": whisper_text,
                "whisper_segment_indices": [item[0] for item in matches],
                "whisper_covered_ms": covered_ms,
                "window_coverage_ratio": round(min(covered_ms / window_ms, 1.0), 4),
                "shared_token_count": shared_count,
                "lexical_overlap_f1": lexical_f1,
                "lexical_overlap_note": (
                    "lexical overlap only; not confidence, correctness, or translation equivalence"
                ),
                "review_required": True,
                "automatic_merge": False,
            }
        )
    return reviews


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
                "alignment_review": [],
            }
        raise
    engine = result.get("engine", INDIC_ENGINE)
    segments = [
        {**segment, "engine": segment.get("engine", engine)}
        for segment in result.get("segments", [])
    ]
    alignment_review = build_hindi_alignment_review(whisper_segments, segments)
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
        "alignment_review": alignment_review,
        "alignment_summary": {
            "hindi_windows": len(segments),
            "matched_windows": sum(
                item["status"] == "matched_for_review" for item in alignment_review
            ),
            "unmatched_windows": sum(
                item["status"] == "no_whisper_overlap" for item in alignment_review
            ),
            "automatic_merges": 0,
            "review_required": len(alignment_review),
        },
    }
