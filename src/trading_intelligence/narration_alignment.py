"""Conservative lexical alignment of trading narration to chart observations."""
from __future__ import annotations

from typing import Any

import re


_TERMS = {
    "BOS": (r"\bbos\b", r"break of structure"),
    "CHoCH": (r"\bchoch\b", r"change of character"),
    "liquidity_sweep": (r"liquidity sweep", r"stop hunt", r"stops swept"),
    "fair_value_gap": (r"\bfvg\b", r"fair value gap", r"imbalance"),
    "order_block": (r"order block", r"\bob\b"),
    "displacement": (r"displacement", r"impulsive move"),
    "buy_side_liquidity": (r"buy[- ]side liquidity", r"equal highs"),
    "sell_side_liquidity": (r"sell[- ]side liquidity", r"equal lows"),
}


def align_narration_to_chart_events(
    speech_segments: list[dict[str, Any]],
    chart_events: list[dict[str, Any]],
    *,
    tolerance_ms: int = 5000,
) -> dict[str, Any]:
    """Create time-near, keyword-supported links; never treat them as proof.

    Speech segment start/end and chart event timestamp must share the same
    media playback timeline. This function does not translate playback time
    into market time or infer that the speaker's claim is factually correct.
    """
    if not isinstance(speech_segments, list) or not isinstance(chart_events, list):
        raise ValueError("speech_segments and chart_events must be lists.")
    if type(tolerance_ms) is not int or not 0 <= tolerance_ms <= 120000:
        raise ValueError("tolerance_ms must be an integer between 0 and 120000.")
    compiled = {
        label: tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)
        for label, patterns in _TERMS.items()
    }
    links = []
    for segment_index, segment in enumerate(speech_segments):
        if not isinstance(segment, dict):
            raise ValueError(f"speech_segments[{segment_index}] must be an object.")
        start = segment.get("start_ms")
        end = segment.get("end_ms", start)
        text = segment.get("text")
        if type(start) is not int or type(end) is not int or start < 0 or end < start:
            raise ValueError(f"speech_segments[{segment_index}] has invalid timestamps.")
        if not isinstance(text, str):
            raise ValueError(f"speech_segments[{segment_index}].text must be a string.")
        matched_terms = [
            term
            for term, patterns in compiled.items()
            if any(pattern.search(text) for pattern in patterns)
        ]
        if not matched_terms:
            continue
        for event_index, event in enumerate(chart_events):
            if not isinstance(event, dict):
                raise ValueError(f"chart_events[{event_index}] must be an object.")
            timestamp = event.get("timestamp_ms")
            if type(timestamp) is not int or timestamp < 0:
                raise ValueError(f"chart_events[{event_index}].timestamp_ms must be non-negative.")
            distance = (
                0
                if start <= timestamp <= end
                else min(abs(timestamp - start), abs(timestamp - end))
            )
            if distance > tolerance_ms:
                continue
            event_type = str(event.get("event_type", ""))
            payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
            concepts = payload.get("concepts", [])
            event_terms = set(concepts) if isinstance(concepts, list) else set()
            event_terms.add(event_type)
            overlap = sorted(term for term in matched_terms if term in event_terms)
            links.append(
                {
                    "speech_segment_index": segment_index,
                    "chart_event_index": event_index,
                    "speech_timestamp_ms": start,
                    "chart_timestamp_ms": timestamp,
                    "temporal_distance_ms": distance,
                    "narrated_terms": matched_terms,
                    "chart_event_type": event_type,
                    "shared_concepts": overlap,
                    "alignment_status": "temporal_and_lexical_candidate",
                    "evidence_status": "unverified_cross_modal_link",
                }
            )
    return {
        "schema_version": "narration_chart_alignment_v1",
        "link_count": len(links),
        "links": links,
        "timeline_basis": "shared_video_playback_time_required",
        "limitations": [
            "Keyword matches do not establish that the narration is accurate.",
            "Temporal proximity does not prove the speaker refers to the detected event.",
            "No market-time mapping is inferred from video playback timestamps.",
            "Human review is required before strategy rules use these links.",
        ],
    }
