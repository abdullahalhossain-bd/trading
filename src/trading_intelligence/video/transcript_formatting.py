"""Readable transcript rendering that preserves recognized wording."""

from __future__ import annotations

from typing import Any


def format_timestamped_transcript(segments: list[dict[str, Any]]) -> str:
    """Render timestamped paragraphs, preferring safe display text over raw ASR text."""
    lines: list[str] = []
    for segment in segments:
        text = " ".join(str(segment.get("display_text") or segment.get("text") or "").split())
        if not text:
            continue
        start = segment.get("start_ms")
        end = segment.get("end_ms")
        if isinstance(start, (int, float)) and isinstance(end, (int, float)):
            stamp = f"[{_timestamp(start)} - {_timestamp(end)}]"
            lines.append(f"{stamp} {text}")
        else:
            lines.append(text)
    return "\n\n".join(lines) + ("\n" if lines else "")


def _timestamp(milliseconds: int | float) -> str:
    total_seconds = max(0, int(milliseconds // 1000))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
