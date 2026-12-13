from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api.routes import (
    get_unified_dashboard,
    get_video_zone_evidence,
    get_video_zone_evidence_frame,
    get_video_zone_evidence_version,
    review_video_zone_evidence,
)
from trading_intelligence.api.schemas import ZoneEvidenceReviewRequest
from trading_intelligence.api.video_processing_routes import (
    get_video_job_status,
    get_video_processing_status,
    start_video_processing,
)
from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob


def _database():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    return engine


def test_start_video_processing_persists_one_idempotent_job_and_status_is_pollable():
    engine = _database()
    try:
        with Session(engine, expire_on_commit=False) as session:
            source = VideoSource(
                source_type="youtube",
                source_uri="https://www.youtube.com/watch?v=sample123",
                title="Sample",
                metadata_json={},
            )
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                external_id="sample123",
                title="Sample",
                status="stored",
                storage_uri="local-video://sample.mp4",
                metadata_json={
                    "qwen_transcript_intelligence": {
                        "status": "partial",
                        "coverage_status": "partial",
                        "covered_segment_count": 18,
                    },
                    "strategy_research": {"status": "research_only"},
                    "learning_orchestration": {"status": "blocked"},
                    "backtest_validation": {"status": "blocked_missing_verified_inputs"},
                    "trader_thinking": {"status": "blocked"},
                },
            )
            session.add(video)
            session.commit()

            first = start_video_processing(video.id, session)
            second = start_video_processing(video.id, session)
            assert first["status"] == "queued"
            assert first["created"] is True
            assert second["job_id"] == first["job_id"]
            assert second["created"] is False
            assert second["already_active"] is True

            jobs = list(session.scalars(select(VideoProcessingJob)).all())
            assert len(jobs) == 1
            assert jobs[0].status == "queued"

            status = get_video_processing_status(video.id, session)
            assert status["processing"]["status"] == "not_started"
            assert status["processing"]["progress_percent"] == 0
            assert status["job"]["job_id"] == first["job_id"]
            assert status["job"]["status"] == "queued"
            assert status["qwen_transcript_intelligence"]["coverage_status"] == "partial"
            assert status["qwen_transcript_intelligence"]["covered_segment_count"] == 18
            assert status["strategy_research"]["status"] == "research_only"
            assert status["learning_orchestration"]["status"] == "blocked"
            assert status["backtest_validation"]["status"] == "blocked_missing_verified_inputs"
            assert status["trader_thinking"]["status"] == "blocked"
            assert status["safety"]["live_execution_enabled"] is False

            job_status = get_video_job_status(first["job_id"], session)
            assert job_status["video_id"] == video.id
            assert job_status["attempts"] == 0
    finally:
        engine.dispose()


def test_start_video_processing_rejects_missing_video():
    engine = _database()
    try:
        with Session(engine) as session:
            try:
                start_video_processing(404, session)
            except Exception as exc:
                assert getattr(exc, "status_code", None) == 404
            else:
                raise AssertionError("Expected missing video to return HTTP 404.")
    finally:
        engine.dispose()


def test_start_video_processing_rejects_video_without_storage():
    engine = _database()
    try:
        with Session(engine) as session:
            source = VideoSource(
                source_type="upload",
                source_uri="local-video://missing.mp4",
                title="Missing",
                metadata_json={},
            )
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                title="Missing",
                status="stored",
                storage_uri=None,
                metadata_json={},
            )
            session.add(video)
            session.commit()
            try:
                start_video_processing(video.id, session)
            except Exception as exc:
                assert getattr(exc, "status_code", None) == 409
            else:
                raise AssertionError("Expected missing storage to return HTTP 409.")
            assert session.scalars(select(VideoProcessingJob)).all() == []
    finally:
        engine.dispose()


def test_progress_retry_resets_stale_timestamps_and_error():
    from trading_intelligence.video.pipeline import _progress

    engine = _database()
    try:
        with Session(engine, expire_on_commit=False) as session:
            source = VideoSource(
                source_type="youtube",
                source_uri="https://www.youtube.com/watch?v=retry123",
                title="Retry",
                metadata_json={},
            )
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                external_id="retry123",
                title="Retry",
                status="stored",
                storage_uri="local-video://retry.mp4",
                metadata_json={
                    "automatic_processing": {
                        "status": "failed",
                        "started_at": "old-start",
                        "finished_at": "old-finish",
                        "error": "old-error",
                    }
                },
            )
            session.add(video)
            session.commit()

            _progress(session, video.id, "processing", "probe", [])

            state = session.get(Video, video.id).metadata_json["automatic_processing"]
            assert state["status"] == "processing"
            assert state["started_at"] != "old-start"
            assert "finished_at" not in state
            assert state["error"] is None
    finally:
        engine.dispose()


def test_zone_evidence_api_returns_only_valid_storage_document(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import trading_intelligence.api.routes as api_routes

    engine = _database()
    try:
        evidence_dir = tmp_path / "processed" / "video_1"
        evidence_dir.mkdir(parents=True)
        frame_dir = evidence_dir / "frames"
        frame_dir.mkdir()
        frame_path = frame_dir / "frame_000001.jpg"
        frame_path.write_bytes(b"frame")
        document = {
            "schema_version": "video_zone_evidence_v1",
            "video_id": 1,
            "evidence_count": 0,
            "records": [],
        }
        (evidence_dir / "zone_evidence.json").write_text(json.dumps(document), encoding="utf-8")
        monkeypatch.setattr(api_routes, "VideoStorage", lambda: SimpleNamespace(root=tmp_path))

        with Session(engine, expire_on_commit=False) as session:
            source = VideoSource(
                source_type="upload",
                source_uri="upload-sha256://evidence",
                title="Evidence",
                metadata_json={},
            )
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                title="Evidence",
                status="needs_review",
                storage_uri="local-video://evidence.mp4",
                metadata_json={
                    "zone_evidence": {"path": "processed/video_1/zone_evidence.json"},
                    "frame_extraction": {"output_dir": "processed/video_1/frames"},
                },
            )
            session.add(video)
            session.commit()

            result = get_video_zone_evidence(video.id, session)
            assert result["schema_version"] == "video_zone_evidence_v1"
            assert result["video_id"] == video.id

            served_frame = get_video_zone_evidence_frame(video.id, "frame_000001.jpg", session)
            assert str(served_frame.path) == str(frame_path)
    finally:
        engine.dispose()


def test_unified_dashboard_is_served():
    response = get_unified_dashboard()
    content = response.body.decode("utf-8")
    assert "Trading Intelligence Pipeline" in content
    assert "/api/v1/videos/import" in content
    assert "/api/v1/videos/" in content


def test_zone_review_is_append_only_and_returned_with_evidence(tmp_path, monkeypatch):
    import hashlib
    import json
    from types import SimpleNamespace

    import trading_intelligence.api.routes as api_routes

    engine = _database()
    try:
        evidence_dir = tmp_path / "processed" / "video_1"
        frame_dir = evidence_dir / "frames"
        frame_dir.mkdir(parents=True)
        frame_path = frame_dir / "frame_000001.jpg"
        frame_path.write_bytes(b"review-frame")
        zone_id = "video-1-event-9"
        original_record = {
            "zone_id": zone_id,
            "video_id": 1,
            "video_sha256": "source-video-sha",
            "source_event_id": 9,
            "timestamp_ms": 5000,
            "reasoning_summary": "Original AI explanation.",
            "frame_reference": {
                "status": "available",
                "path": "processed/video_1/frames/frame_000001.jpg",
                "sha256": hashlib.sha256(b"review-frame").hexdigest(),
            },
            "review_status": "pending_review",
        }
        evidence_path = evidence_dir / "zone_evidence.json"
        evidence_path.write_text(
            json.dumps(
                {
                    "schema_version": "video_zone_evidence_v1",
                    "video_id": 1,
                    "records": [original_record],
                }
            ),
            encoding="utf-8",
        )
        archived_bytes = evidence_path.read_bytes()
        archived_sha256 = hashlib.sha256(archived_bytes).hexdigest()
        archive_dir = evidence_dir / "versions"
        archive_dir.mkdir()
        (archive_dir / f"zone_evidence_{archived_sha256}.json").write_bytes(archived_bytes)
        monkeypatch.setattr(
            api_routes,
            "VideoStorage",
            lambda: SimpleNamespace(
                root=tmp_path,
                sha256_file=lambda path: hashlib.sha256(path.read_bytes()).hexdigest(),
            ),
        )

        with Session(engine, expire_on_commit=False) as session:
            source = VideoSource(
                source_type="upload",
                source_uri="upload-sha256://review",
                title="Review",
                metadata_json={},
            )
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                title="Review",
                status="needs_review",
                storage_uri="local-video://review.mp4",
                metadata_json={"zone_evidence": {"path": "processed/video_1/zone_evidence.json"}},
            )
            session.add(video)
            session.commit()

            archived_document = get_video_zone_evidence_version(
                video.id,
                archived_sha256,
                session,
            )
            assert (
                archived_document["records"][0]["reasoning_summary"] == "Original AI explanation."
            )

            result = review_video_zone_evidence(
                video.id,
                zone_id,
                ZoneEvidenceReviewRequest(
                    decision="corrected",
                    rationale="The marked zone starts before the actual swing.",
                    correction={"corrected_kind": "demand", "note": "Use the later base."},
                ),
                reviewer_identity="human-reviewer",
                session=session,
            )
            assert result["original_evidence_preserved"] is True
            assert result["review_version"] == 1
            assert result["reanalysis_status"] == "queued"
            assert isinstance(result["reanalysis_job_id"], int)
            reanalysis_job = session.get(VideoProcessingJob, result["reanalysis_job_id"])
            assert reanalysis_job is not None
            assert reanalysis_job.status == "queued"
            assert reanalysis_job.result_json["job_kind"] == "zone_correction_reanalysis"

            returned = get_video_zone_evidence(video.id, session)
            record = returned["records"][0]
            assert record["reasoning_summary"] == "Original AI explanation."
            assert record["review_status"] == "correction_reanalysis_queued"
            assert record["latest_review"]["reanalysis_status"] == "queued"
            assert record["latest_review"]["decision"] == "corrected"
            assert record["latest_review"]["review_version"] == 1
            assert record["latest_review"]["source_evidence_sha256"]
            assert record["latest_review"]["correction"]["corrected_kind"] == "demand"

            reanalysis_job.status = "completed"
            session.flush()
            completed_reanalysis = get_video_zone_evidence(video.id, session)
            assert (
                completed_reanalysis["records"][0]["review_status"]
                == "correction_reprocessed_needs_approval"
            )
            assert (
                completed_reanalysis["records"][0]["latest_review"]["reanalysis_status"]
                == "completed"
            )

            approved = review_video_zone_evidence(
                video.id,
                zone_id,
                ZoneEvidenceReviewRequest(
                    decision="approved",
                    rationale="The original frame and final zone boundaries were checked.",
                ),
                reviewer_identity="human-reviewer",
                session=session,
            )
            assert approved["review_status"] == "human_approved"
            assert approved["review_version"] == 2

            frame_path.write_bytes(b"tampered-frame")
            try:
                review_video_zone_evidence(
                    video.id,
                    zone_id,
                    ZoneEvidenceReviewRequest(
                        decision="approved",
                        rationale="Attempting to approve after a frame integrity change.",
                    ),
                    reviewer_identity="human-reviewer",
                    session=session,
                )
            except Exception as exc:
                assert getattr(exc, "status_code", None) == 409
            else:
                raise AssertionError("Approval must fail when the source frame hash changes.")
    finally:
        engine.dispose()


def test_zone_reviewer_authentication_resolves_only_configured_identity(monkeypatch):
    from types import SimpleNamespace

    import pytest
    from fastapi import HTTPException

    import trading_intelligence.api.routes as api_routes

    monkeypatch.setattr(
        api_routes,
        "get_settings",
        lambda: SimpleNamespace(zone_review_api_keys={"secret-token": "reviewer-7"}),
    )
    assert api_routes.require_zone_reviewer("secret-token") == "reviewer-7"

    for token in (None, "", "wrong-token", "tøken"):
        with pytest.raises(HTTPException) as error:
            api_routes.require_zone_reviewer(token)
        assert error.value.status_code == 401


def test_zone_reviewer_authentication_fails_closed_without_credentials(monkeypatch):
    from types import SimpleNamespace

    import pytest
    from fastapi import HTTPException

    import trading_intelligence.api.routes as api_routes

    monkeypatch.setattr(
        api_routes,
        "get_settings",
        lambda: SimpleNamespace(zone_review_api_keys={}),
    )
    with pytest.raises(HTTPException) as error:
        api_routes.require_zone_reviewer("any-token")
    assert error.value.status_code == 503
