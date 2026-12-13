from __future__ import annotations

from trading_intelligence.video.pipeline import STAGES, _frame_range_fingerprint


def test_automatic_video_pipeline_declares_ordered_media_stages_and_gates() -> None:
    assert STAGES == [
        "probe",
        "extract_frames",
        "transcribe",
        "speaker_attribution",
        "analyze_transcript",
        "definition_learning",
        "multimodal_chunks",
        "build_observation_ledger",
        "strategy_research",
        "learning_orchestration",
        "backtest_validation",
        "auto_self_learning",
    ]
    assert len(STAGES) == len(set(STAGES))


def test_one_hour_video_is_partitioned_into_twelve_five_minute_chunks() -> None:
    from trading_intelligence.video.pipeline import _build_chunk_ranges

    chunks = _build_chunk_ranges(frame_count=3600, fps=1.0, chunk_seconds=300)

    assert len(chunks) == 12
    assert chunks[0] == (0, 1, 300)
    assert chunks[-1] == (11, 3301, 3600)
    assert all(end - start + 1 == 300 for _, start, end in chunks)


def test_multimodal_chunk_fingerprint_changes_when_frame_bytes_change(tmp_path) -> None:
    storage_root = tmp_path / "storage"
    frame_dir = storage_root / "frames"
    frame_dir.mkdir(parents=True)
    first = frame_dir / "frame_000001.jpg"
    second = frame_dir / "frame_000002.jpg"
    first.write_bytes(b"frame-one")
    second.write_bytes(b"frame-two")

    original = _frame_range_fingerprint(storage_root, frame_dir, 1, 2)
    second.write_bytes(b"changed-frame-two")
    changed = _frame_range_fingerprint(storage_root, frame_dir, 1, 2)

    assert changed != original


def test_multimodal_chunk_fingerprint_rejects_missing_frame(tmp_path) -> None:
    storage_root = tmp_path / "storage"
    frame_dir = storage_root / "frames"
    frame_dir.mkdir(parents=True)
    (frame_dir / "frame_000001.jpg").write_bytes(b"frame-one")

    try:
        _frame_range_fingerprint(storage_root, frame_dir, 1, 2)
    except FileNotFoundError as exc:
        assert "Stage artifact was not found" in str(exc)
    else:
        raise AssertionError("A missing chunk frame must invalidate its checkpoint.")
