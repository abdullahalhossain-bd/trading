import hashlib
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from trading_intelligence.api import routes as api_routes
from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob
from trading_intelligence.database.models.video_processing_stage import VideoProcessingStage
from trading_intelligence.video import pipeline
from trading_intelligence.video.job_queue import enqueue_video_processing
from trading_intelligence.video.stage_checkpoints import write_json_atomic
from trading_intelligence.video.storage import VideoStorage


def test_pipeline_restart_resumes_after_failed_stage_without_repeating_completed_stages(
    monkeypatch, tmp_path
):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    storage = VideoStorage(root=tmp_path / "media", max_size_bytes=1024 * 1024)
    storage.root.mkdir(parents=True)
    source_path = storage.root / "source.mp4"
    source_bytes = b"validated-video-fixture"
    source_path.write_bytes(source_bytes)

    with factory() as session:
        source = VideoSource(
            source_type="upload",
            source_uri="local-video://source.mp4",
            title="Resume fixture",
            metadata_json={},
        )
        session.add(source)
        session.flush()
        video = Video(
            source_id=source.id,
            title="Resume fixture",
            duration_ms=1000,
            status="stored",
            storage_uri="local-video://source.mp4",
            sha256=hashlib.sha256(source_bytes).hexdigest(),
            metadata_json={},
        )
        session.add(video)
        session.flush()
        job, _ = enqueue_video_processing(session, video.id)
        session.commit()
        video_id, job_id = video.id, job.id

    monkeypatch.setattr(pipeline, "get_session_factory", lambda: factory)
    monkeypatch.setattr(pipeline, "VideoStorage", lambda: storage)

    calls = {"probe": 0, "frames": 0, "transcribe": 0, "analyze": 0, "chunks": 0}

    def fake_probe(_video_id: int, _session: Session):
        calls["probe"] += 1
        return {"duration_ms": 1000}

    def fake_extract(
        _video_id: int,
        *,
        fps: float,
        max_frames: int,
        session: Session,
    ):
        calls["frames"] += 1
        frame_dir = storage.root / "processed" / f"video_{video_id}" / "frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        (frame_dir / "frame_000001.jpg").write_bytes(b"frame-one")
        video_record = session.get(Video, video_id)
        metadata = dict(video_record.metadata_json or {})
        metadata["frame_extraction"] = {
            "frame_count": 1,
            "fps": fps,
            "output_dir": frame_dir.relative_to(storage.root).as_posix(),
            "max_frames": max_frames,
        }
        video_record.metadata_json = metadata
        session.commit()
        return {"frame_count": 1}

    def fake_transcribe(
        _video_id: int,
        session: Session,
        *,
        model_size: str,
        language: str | None = None,
    ):
        calls["transcribe"] += 1
        audio_dir = storage.root / "processed" / f"video_{video_id}" / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        (audio_dir / "speech_16khz_mono.wav").write_bytes(b"audio")
        write_json_atomic(
            audio_dir / "transcript.json",
            {"language": "en", "segments": []},
        )
        video_record = session.get(Video, video_id)
        metadata = dict(video_record.metadata_json or {})
        metadata["transcription"] = {
            "status": "completed",
            "model": model_size,
            "language": "en",
            "transcript_path": (audio_dir / "transcript.json").relative_to(storage.root).as_posix(),
        }
        video_record.metadata_json = metadata
        session.commit()

    def fake_analyze(_video_id: int, session: Session):
        calls["analyze"] += 1
        if calls["analyze"] == 1:
            raise RuntimeError("simulated crash after transcript stage")
        video_record = session.get(Video, video_id)
        transcript_relative = video_record.metadata_json["transcription"]["transcript_path"]
        transcript_path = storage.root / transcript_relative
        analysis_path = transcript_path.parent / "transcript_analysis.json"
        write_json_atomic(analysis_path, {"analyzer": "test", "segment_count": 0})
        metadata = dict(video_record.metadata_json or {})
        metadata["transcript_analysis"] = {
            "status": "completed",
            "analysis_path": analysis_path.relative_to(storage.root).as_posix(),
            "segment_count": 0,
        }
        video_record.metadata_json = metadata
        session.commit()
        return {"segment_count": 0}

    def fake_chunks(
        _video_id: int,
        frame_dir: Path,
        _frame_count: int,
        _fps: float,
        job_id: int | None = None,
        worker_limit: int | None = None,
        frame_artifact_records: list[dict[str, object]] | None = None,
    ):
        calls["chunks"] += 1
        output = storage.root / "processed" / f"video_{video_id}" / "zone_analysis"
        output.mkdir(parents=True, exist_ok=True)
        path = output / "chunk_0000.json"
        write_json_atomic(path, {"chunk_index": 0, "frames": 1})
        return [
            {
                "status": "completed",
                "start_frame": 1,
                "end_frame": 1,
                "zone_analysis_path": path.relative_to(storage.root).as_posix(),
                "errors": [],
            }
        ]

    monkeypatch.setattr(api_routes, "probe_stored_video", fake_probe)
    monkeypatch.setattr(api_routes, "extract_video_frames", fake_extract)
    monkeypatch.setattr(api_routes, "analyze_stored_transcript", fake_analyze)
    monkeypatch.setattr(pipeline, "transcribe_video", fake_transcribe)
    monkeypatch.setattr(pipeline, "_run_multimodal_chunks", fake_chunks)

    try:
        pipeline.process_video_pipeline(video_id, job_id=job_id)
        with factory() as session:
            video = session.get(Video, video_id)
            assert video.metadata_json["automatic_processing"]["status"] == "failed"
            stages = {
                item.stage_name: item
                for item in session.scalars(
                    select(VideoProcessingStage).where(VideoProcessingStage.job_id == job_id)
                ).all()
            }
            assert stages["probe"].status == "completed"
            assert stages["extract_frames"].status == "completed"
            assert stages["transcribe"].status == "completed"
            assert stages["speaker_attribution"].status == "completed"
            assert stages["analyze_transcript"].status == "failed"

        pipeline.process_video_pipeline(video_id, job_id=job_id)

        assert calls == {
            "probe": 1,
            "frames": 1,
            "transcribe": 1,
            "analyze": 2,
            "chunks": 1,
        }
        with factory() as session:
            video = session.get(Video, video_id)
            job = session.get(VideoProcessingJob, job_id)
            assert video.metadata_json["automatic_processing"]["status"] == (
                "completed_needs_review"
            )
            assert video.metadata_json["automatic_processing"]["progress_percent"] == 100
            assert job.status == "queued"
            stages = list(
                session.scalars(
                    select(VideoProcessingStage).where(VideoProcessingStage.job_id == job_id)
                ).all()
            )
            assert len(stages) == 12
            assert all(
                stage.status
                == (
                    "partial"
                    if stage.stage_name
                    in {
                        "learning_orchestration",
                        "backtest_validation",
                        "auto_self_learning",
                    }
                    else "completed"
                )
                for stage in stages
            )
            assert {stage.stage_name for stage in stages} >= {
                "speaker_attribution",
                "definition_learning",
                "auto_self_learning",
            }
    finally:
        engine.dispose()
