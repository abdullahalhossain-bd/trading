from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoEvent, VideoSource
from trading_intelligence.database.models.video_processing_stage import VideoProcessingStage
from trading_intelligence.video.job_queue import enqueue_video_processing
from trading_intelligence.video.pipeline import (
    _frame_range_fingerprint,
    _upsert_video_event,
)
from trading_intelligence.video.stage_checkpoints import (
    begin_stage,
    collect_artifact_records,
    complete_stage,
    fingerprint_for,
    get_stage_artifact_records,
    write_json_atomic,
)


def _database():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    return engine


def _create_job(session: Session) -> tuple[int, int]:
    source = VideoSource(
        source_type="upload",
        source_uri="local-video://checkpoint.mp4",
        title="Checkpoint",
        metadata_json={},
    )
    session.add(source)
    session.flush()
    video = Video(
        source_id=source.id,
        title="Checkpoint",
        status="stored",
        storage_uri="local-video://checkpoint.mp4",
        sha256="b" * 64,
        metadata_json={},
    )
    session.add(video)
    session.flush()
    job, _ = enqueue_video_processing(session, video.id)
    video_id, job_id = video.id, job.id
    session.commit()
    return video_id, job_id


def test_stage_checkpoint_reuses_only_matching_fingerprint_and_verified_artifacts(tmp_path):
    engine = _database()
    storage = tmp_path / "storage"
    storage.mkdir()
    artifact = storage / "frames" / "frame_000001.jpg"
    artifact.parent.mkdir()
    artifact.write_bytes(b"frame-bytes")
    fingerprint = fingerprint_for("extract_frames", {"fps": 0.2, "source": "sha256"})

    try:
        with Session(engine) as session:
            _video_id, job_id = _create_job(session)
            should_execute, previous = begin_stage(
                session, job_id, "extract_frames", fingerprint, storage
            )
            assert should_execute is True
            assert previous == {}
            complete_stage(
                session,
                job_id,
                "extract_frames",
                fingerprint,
                storage,
                [artifact],
                result_json={"frame_count": 1},
            )
            manifest = get_stage_artifact_records(session, job_id, "extract_frames")
            assert manifest == collect_artifact_records(storage, [artifact])

        with Session(engine) as session:
            should_execute, previous = begin_stage(
                session, job_id, "extract_frames", fingerprint, storage
            )
            assert should_execute is False
            assert previous == {"frame_count": 1}

        artifact.write_bytes(b"corrupted")
        with Session(engine) as session:
            should_execute, previous = begin_stage(
                session, job_id, "extract_frames", fingerprint, storage
            )
            assert should_execute is True
            assert previous == {}
            stage = session.scalar(
                select(VideoProcessingStage).where(
                    VideoProcessingStage.job_id == job_id,
                    VideoProcessingStage.stage_name == "extract_frames",
                )
            )
            assert stage.attempts == 2
            assert stage.status == "running"
    finally:
        engine.dispose()


def test_stage_checkpoint_rejects_changed_inputs_and_partial_outputs(tmp_path):
    engine = _database()
    storage = tmp_path / "storage"
    storage.mkdir()
    artifact = storage / "transcript.json"
    artifact.write_text('{"segments": []}', encoding="utf-8")
    first_fingerprint = fingerprint_for("transcribe", {"model": "base"})
    second_fingerprint = fingerprint_for("transcribe", {"model": "small"})

    try:
        with Session(engine) as session:
            _video_id, job_id = _create_job(session)
            begin_stage(session, job_id, "transcribe", first_fingerprint, storage)
            complete_stage(
                session,
                job_id,
                "transcribe",
                first_fingerprint,
                storage,
                [artifact],
                result_json={"segments": 0},
                status="partial",
            )

        with Session(engine) as session:
            should_execute, _ = begin_stage(
                session, job_id, "transcribe", first_fingerprint, storage
            )
            assert should_execute is True

        with Session(engine) as session:
            complete_stage(
                session,
                job_id,
                "transcribe",
                first_fingerprint,
                storage,
                [artifact],
                result_json={"segments": 0},
            )

        with Session(engine) as session:
            should_execute, _ = begin_stage(
                session, job_id, "transcribe", second_fingerprint, storage
            )
            assert should_execute is True
    finally:
        engine.dispose()


def test_artifact_manifest_rejects_paths_outside_storage_root(tmp_path):
    storage = tmp_path / "storage"
    storage.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"private")
    try:
        collect_artifact_records(storage, [outside])
    except ValueError as exc:
        assert "escapes" in str(exc)
    else:
        raise AssertionError("Expected artifact path traversal to be rejected.")


def test_atomic_json_writer_replaces_file_without_leaving_temp_files(tmp_path):
    path = tmp_path / "nested" / "result.json"
    write_json_atomic(path, {"status": "complete", "count": 2})

    assert path.read_text(encoding="utf-8") == '{\n  "status": "complete",\n  "count": 2\n}'
    assert list(path.parent.iterdir()) == [path]


def test_video_event_upsert_is_idempotent_for_same_key():
    engine = _database()
    try:
        with Session(engine) as session:
            video_id, _job_id = _create_job(session)
            event = VideoEvent(
                video_id=video_id,
                event_type="chart_ocr_observation",
                timestamp_ms=1000,
                description="first",
                payload={"text": "first"},
                idempotency_key=f"video:{video_id}:ocr:1",
            )
            _upsert_video_event(session, event)
            session.commit()

        with Session(engine) as session:
            replacement = VideoEvent(
                video_id=video_id,
                event_type="chart_ocr_observation",
                timestamp_ms=1000,
                description="updated",
                payload={"text": "updated"},
                idempotency_key=f"video:{video_id}:ocr:1",
            )
            _upsert_video_event(session, replacement)
            session.commit()
            events = list(session.scalars(select(VideoEvent)).all())
            assert len(events) == 1
            assert events[0].description == "updated"
            assert events[0].payload == {"text": "updated"}
    finally:
        engine.dispose()



def test_frame_range_fingerprint_reuses_verified_manifest_without_rehashing(tmp_path, monkeypatch):
    storage = tmp_path / "storage"
    frame_dir = storage / "processed" / "video_1" / "frames"
    frame_dir.mkdir(parents=True)
    for index in range(1, 4):
        (frame_dir / f"frame_{index:06d}.jpg").write_bytes(f"frame-{index}".encode())

    manifest = collect_artifact_records(storage, [frame_dir])
    expected = _frame_range_fingerprint(storage, frame_dir, 1, 3)

    def fail_if_rehashed(*_args, **_kwargs):
        raise AssertionError("A verified frame manifest should avoid another disk hash pass.")

    monkeypatch.setattr(
        "trading_intelligence.video.pipeline.collect_artifact_records",
        fail_if_rehashed,
    )
    actual = _frame_range_fingerprint(
        storage, frame_dir, 1, 3, artifact_records=manifest
    )
    assert actual == expected


def test_frame_range_fingerprint_rejects_incomplete_manifest(tmp_path):
    storage = tmp_path / "storage"
    frame_dir = storage / "frames"
    frame_dir.mkdir(parents=True)
    (frame_dir / "frame_000001.jpg").write_bytes(b"one")

    try:
        _frame_range_fingerprint(
            storage,
            frame_dir,
            1,
            1,
            artifact_records=[],
        )
    except FileNotFoundError as exc:
        assert "verified manifest" in str(exc)
    else:
        raise AssertionError("Expected an incomplete frame manifest to be rejected.")
