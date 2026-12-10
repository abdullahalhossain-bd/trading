"""Unicode-script diagnostics for multilingual ASR output.

Script checks are advisory: code-switching and transliteration are valid speech.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

_SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "bengali": ((0x0980, 0x09FF),),
    "devanagari": ((0x0900, 0x097F),),
    "arabic": ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
    "latin": ((0x0041, 0x005A), (0x0061, 0x007A)),
}
_LANGUAGE_SCRIPT = {
    "bn": "bengali",
    "as": "bengali",
    "hi": "devanagari",
    "mr": "devanagari",
    "ne": "devanagari",
    "ur": "arabic",
    "ar": "arabic",
    "fa": "arabic",
    "en": "latin",
}


def script_counts(text: str) -> dict[str, int]:
    """Count letters in supported writing systems; ignore digits and punctuation."""
    counts: Counter[str] = Counter()
    for char in text:
        code = ord(char)
        for script, ranges in _SCRIPT_RANGES.items():
            if any(start <= code <= end for start, end in ranges):
                counts[script] += 1
                break
    return dict(counts)


def script_language_mismatch(text: str, language: str | None) -> bool:
    """Return True only when text has letters but none in the expected script."""
    expected = _LANGUAGE_SCRIPT.get((language or "").lower())
    if expected is None:
        return False
    counts = script_counts(text)
    return bool(counts) and counts.get(expected, 0) == 0


def analyze_script_quality(segments: list[dict[str, Any]], language: str | None) -> dict[str, Any]:
    """Return per-segment script warnings without rewriting the recognized words."""
    distribution: Counter[str] = Counter()
    mismatches: list[int] = []
    for index, segment in enumerate(segments):
        text = str(segment.get("text") or "")
        distribution.update(script_counts(text))
        if script_language_mismatch(text, language):
            mismatches.append(index)
    return {
        "expected_script": _LANGUAGE_SCRIPT.get((language or "").lower()),
        "script_distribution": dict(distribution),
        "script_mismatch_segment_indices": mismatches,
        "script_mismatch_segment_count": len(mismatches),
    }
