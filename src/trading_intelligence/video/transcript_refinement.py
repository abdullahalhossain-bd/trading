"""Conservative text cleanup for ASR segments.

This module intentionally does not perform machine translation, grammar rewriting,
or speculative word substitution. Such changes require a verified reference.
"""

from __future__ import annotations

import re
from typing import Any


def refine_segment_text(text: str) -> str:
    """Normalize whitespace and remove control characters while preserving words."""
    cleaned = "".join(char for char in text if char in "\n\t" or ord(char) >= 32)
    return re.sub(r"\s+", " ", cleaned).strip()


def refine_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return copied segments with a separate display_text; keep raw ASR text intact."""
    refined = []
    for segment in segments:
        item = dict(segment)
        item["display_text"] = refine_segment_text(str(segment.get("text") or ""))
        refined.append(item)
    return refined
