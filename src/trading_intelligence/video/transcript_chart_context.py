"""Attach nearby timestamped speech cues to chart-frame review records.

Speech context is supporting evidence only. It never promotes a CV candidate,
classifies a trade setup, or authorizes zone reuse.
"""

from __future__ import annotations

import re
from typing import Any

_SWEEP_RE = re.compile(r"\b(?:sweep|swept|sweeping|sweep failure|wick sweep|trade sweep)\b", re.I)
_TS_RE = re.compile(r"\bTS\b", re.I)
_WICK_RE = re.compile(r"\bwick(?:s)?\b", re.I)
_LIQUIDITY_RE = re.compile(r"\bliquidity\b", re.I)
_FIB_RE = re.compile(r"\b(?:fib|fibonacci)\b", re.I)
_FIB_LEVEL_RE = re.compile(r"(?<!\d)(?:0(?:\.0)?|0\.6|1\.0|60\s*(?:%|percent))(?!\d)", re.I)


def transcript_context_for_frame(
    segments: list[dict[str, Any]],
    frame_time_ms: int,
    *,
    window_ms: int = 15_000,
) -> dict[str, Any]:
    """Return transcript cues near a frame timestamp, preserving source evidence."""
    if frame_time_ms < 0 or window_ms < 0:
        raise ValueError("frame_time_ms and window_ms must be non-negative")

    nearby: list[dict[str, Any]] = []
    for segment in segments:
        start = segment.get("start_ms")
        end = segment.get("end_ms")
        text = str(segment.get("text") or "").strip()
        if (
            not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
            or end < start
            or not text
        ):
            continue
        if end < frame_time_ms - window_ms or start > frame_time_ms + window_ms:
            continue
        nearby.append(
            {
                "start_ms": int(start),
                "end_ms": int(end),
                "text": text,
            }
        )

    combined = " ".join(item["text"] for item in nearby)
    has_sweep = bool(_SWEEP_RE.search(combined) or _TS_RE.search(combined))
    has_wick = bool(_WICK_RE.search(combined))
    has_liquidity = bool(_LIQUIDITY_RE.search(combined))
    has_fib = bool(_FIB_RE.search(combined))
    has_fib_level = bool(_FIB_LEVEL_RE.search(combined))

    cues: list[str] = []
    if has_sweep and has_wick:
        cues.append("possible_wick_sweep_discussion")
    if has_sweep and has_liquidity:
        cues.append("liquidity_sweep_discussion")
    if has_wick and (has_fib or has_fib_level):
        cues.append("fib_or_percentage_wick_measurement_discussion")
    if has_fib and has_fib_level:
        cues.append("fib_levels_discussion")

    return {
        "status": "transcript_context_found" if nearby else "no_nearby_transcript",
        "frame_time_ms": frame_time_ms,
        "window_ms": window_ms,
        "cues": cues,
        "evidence": nearby,
        "interpretation": "speech_context_only_not_visual_confirmation",
    }
