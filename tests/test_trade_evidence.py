from dataclasses import dataclass

import pytest

from trading_intelligence.video.trade_evidence import build_trade_evidence_timeline


@dataclass
class Event:
    id: int
    event_type: str
    timestamp_ms: int
    description: str
    payload: dict


def test_links_chart_observations_to_nearby_trade_candidate():
    candidate = {
        "candidate_id": 1,
        "start_ms": 100_000,
        "end_ms": 130_000,
        "execution_status": "unknown",
    }
    events = [
        Event(
            1,
            "chart_ocr_observation",
            95_000,
            "OCR chart labels",
            {"detector": "tesseract_chart_ocr_v1", "frame_index": 10},
        ),
        Event(
            2,
            "chart_structure_observation",
            135_000,
            "Candle geometry",
            {
                "detector": "opencv_color_components_hough_v2",
                "frame_index": 14,
                "counts": {"candle_geometry_candidates": 5},
            },
        ),
        Event(3, "speech_segment", 110_000, "Speech", {}),
    ]

    result = build_trade_evidence_timeline([candidate], events)

    assert result["candidate_count"] == 1
    assert result["linked_visual_event_count"] == 2
    item = result["items"][0]
    assert item["review_status"] == "visual_evidence_available_unverified"
    assert [entry["event_id"] for entry in item["visual_evidence"]] == [1, 2]
    assert item["visual_evidence"][1]["counts"] == {"candle_geometry_candidates": 5}
    assert item["execution_status"] == "unknown"


def test_ignores_visual_events_outside_matching_window():
    candidate = {"candidate_id": 1, "start_ms": 50_000, "end_ms": 60_000}
    events = [
        Event(1, "chart_ocr_observation", 34_999, "Too early", {}),
        Event(2, "visual_change_candidate", 75_001, "Too late", {}),
    ]

    result = build_trade_evidence_timeline([candidate], events, window_ms=15_000)

    assert result["linked_visual_event_count"] == 0
    assert result["items"][0]["review_status"] == "awaiting_visual_evidence"


def test_rejects_excessive_matching_window():
    with pytest.raises(ValueError, match="window_ms"):
        build_trade_evidence_timeline([], [], window_ms=120_001)
