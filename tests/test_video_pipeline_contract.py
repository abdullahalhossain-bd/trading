from __future__ import annotations

from trading_intelligence.video.pipeline import STAGES


def test_automatic_video_pipeline_declares_ordered_media_stages_and_gates() -> None:
    assert STAGES == [
        "probe",
        "extract_frames",
        "transcribe",
        "analyze_transcript",
        "detect_visual_events",
        "chart_ocr",
        "build_observation_ledger",
    ]
    assert len(STAGES) == len(set(STAGES))
