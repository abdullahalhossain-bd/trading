from __future__ import annotations

import typing


VISUAL_EVIDENCE_TYPES = {
    "chart_ocr_observation",
    "chart_structure_observation",
    "visual_change_candidate",
    "scene_change_candidate",
}


def build_trade_evidence_timeline(
    candidates: list[dict[str, typing.Any]],
    events: list[typing.Any],
    *,
    window_ms: int = 15_000,
) -> dict[str, typing.Any]:
    """Attach nearby persisted visual observations to transcript trade candidates.

    This is timestamp-based evidence retrieval only. It does not verify trades,
    infer order execution, or convert image pixels into market prices.
    """
    if not 0 <= window_ms <= 120_000:
        raise ValueError("window_ms must be between 0 and 120000.")
    if not isinstance(candidates, list):
        raise ValueError("candidates must be a list.")

    timeline: list[dict[str, typing.Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        start_ms = candidate.get("start_ms")
        end_ms = candidate.get("end_ms")
        if (
            not isinstance(start_ms, int)
            or not isinstance(end_ms, int)
            or start_ms < 0
            or end_ms < start_ms
        ):
            continue

        linked_events = []
        for event in events:
            event_type = getattr(event, "event_type", None)
            timestamp_ms = getattr(event, "timestamp_ms", None)
            if event_type not in VISUAL_EVIDENCE_TYPES or not isinstance(timestamp_ms, int):
                continue
            if start_ms - window_ms <= timestamp_ms <= end_ms + window_ms:
                payload = getattr(event, "payload", None) or {}
                linked_events.append(
                    {
                        "event_id": getattr(event, "id", None),
                        "event_type": event_type,
                        "timestamp_ms": timestamp_ms,
                        "delta_from_candidate_start_ms": timestamp_ms - start_ms,
                        "description": getattr(event, "description", None),
                        "detector": payload.get("detector"),
                        "frame_index": payload.get("frame_index"),
                        "counts": payload.get("counts"),
                        "chart_region_candidate": payload.get("chart_region_candidate"),
                        "ocr_candidates": payload.get("candidates"),
                    }
                )
        linked_events.sort(key=lambda item: (item["timestamp_ms"], item["event_id"] or 0))
        timeline.append(
            {
                "candidate": candidate,
                "visual_evidence_count": len(linked_events),
                "visual_evidence": linked_events,
                "review_status": (
                    "visual_evidence_available_unverified"
                    if linked_events
                    else "awaiting_visual_evidence"
                ),
                "execution_status": candidate.get("execution_status", "unknown"),
            }
        )

    return {
        "candidate_count": len(timeline),
        "linked_visual_event_count": sum(
            item["visual_evidence_count"] for item in timeline
        ),
        "matching_window_ms": window_ms,
        "items": timeline,
        "interpretation_note": (
            "Links are based only on timestamps. OCR, candle geometry, and visual changes "
            "remain unverified observations; they do not prove a trade or its execution."
        ),
    }
