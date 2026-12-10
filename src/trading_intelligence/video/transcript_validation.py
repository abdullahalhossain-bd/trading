"""Non-destructive transcript diagnostics and reference-based evaluation."""

from __future__ import annotations

import re
from typing import Any


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def _edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, ref_token in enumerate(reference, start=1):
        current = [row]
        for column, hyp_token in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (ref_token != hyp_token),
                )
            )
        previous = current
    return previous[-1]


def evaluate_transcript(reference: str, hypothesis: str) -> dict[str, Any]:
    """Calculate WER/CER against a human-verified reference.

    Accuracy is never inferred from model confidence.
    """
    ref_words, hyp_words = _tokens(reference), _tokens(hypothesis)
    ref_chars = list(re.sub(r"\s+", "", reference.casefold()))
    hyp_chars = list(re.sub(r"\s+", "", hypothesis.casefold()))
    word_errors = _edit_distance(ref_words, hyp_words)
    char_errors = _edit_distance(ref_chars, hyp_chars)
    return {
        "wer": word_errors / len(ref_words) if ref_words else (0.0 if not hyp_words else 1.0),
        "cer": char_errors / len(ref_chars) if ref_chars else (0.0 if not hyp_chars else 1.0),
        "word_errors": word_errors,
        "reference_word_count": len(ref_words),
        "character_errors": char_errors,
        "reference_character_count": len(ref_chars),
        "reference_required": True,
    }


def diagnose_segments(segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Flag suspicious segments for review; do not silently delete or rewrite them."""
    empty = repeated = long = low_confidence = 0
    for index, segment in enumerate(segments):
        text = " ".join(str(segment.get("text") or "").casefold().split())
        empty += not bool(text)
        previous_text = (
            " ".join(str(segments[index - 1].get("text") or "").casefold().split())
            if index
            else ""
        )
        if index and text and text == previous_text:
            repeated += 1
        try:
            start = segment.get("start", segment.get("start_ms", 0))
            end = segment.get("end", segment.get("end_ms", 0))
            scale = 1000.0 if "start_ms" in segment or "end_ms" in segment else 1.0
            duration = (float(end) - float(start)) / scale
        except (TypeError, ValueError):
            duration = 0.0
        long += duration > 30.0
        logprob = segment.get("avg_logprob")
        no_speech = segment.get("no_speech_prob")
        low_confidence += (isinstance(logprob, (int, float)) and logprob < -1.0) or (
            isinstance(no_speech, (int, float)) and no_speech > 0.5
        )
    return {
        "empty_segment_count": int(empty),
        "consecutive_duplicate_count": repeated,
        "long_segment_review_count": int(long),
        "low_confidence_review_count": int(low_confidence),
        "confidence_is_not_accuracy": True,
    }
