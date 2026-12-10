from __future__ import annotations

from trading_intelligence.video.pipeline import STAGES


def test_automatic_video_pipeline_declares_ordered_media_stages_and_gates() -> None:
    assert STAGES == [
        "probe",
        "extract_frames",
        "transcribe",
        "analyze_transcript",
        "multimodal_chunks",
        "build_observation_ledger",
    ]
    assert len(STAGES) == len(set(STAGES))
