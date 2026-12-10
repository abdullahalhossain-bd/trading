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
        "strategy_research",
    ]
    assert len(STAGES) == len(set(STAGES))


def test_one_hour_video_is_partitioned_into_twelve_five_minute_chunks() -> None:
    from trading_intelligence.video.pipeline import _build_chunk_ranges

    chunks = _build_chunk_ranges(frame_count=3600, fps=1.0, chunk_seconds=300)

    assert len(chunks) == 12
    assert chunks[0] == (0, 1, 300)
    assert chunks[-1] == (11, 3301, 3600)
    assert all(end - start + 1 == 300 for _, start, end in chunks)
