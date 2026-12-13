import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from trading_intelligence.api import routes as api_routes
from trading_intelligence.api.main import app
from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob
from trading_intelligence.database.models.video_processing_stage import VideoProcessingStage
from trading_intelligence.database.session import get_db
from trading_intelligence.video import pipeline, worker
from trading_intelligence.video.job_queue import claim_next_video_job
from trading_intelligence.video.stage_checkpoints import write_json_atomic
from trading_intelligence.video.storage import VideoStorage


def _generate_short_mp4(path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("FFmpeg and FFprobe are required for real-media integration tests.")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=320x240:r=10:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=1000:sample_rate=16000:duration=2",
        "-c:v",
        "mpeg4",
        "-q:v",
        "5",
        "-c:a",
        "aac",
        "-shortest",
        "-movflags",
        "+faststart",
        "-y",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=45)
    if result.returncode != 0:
        pytest.skip(f"Installed FFmpeg cannot generate the test fixture: {result.stderr}")


def test_real_mp4_upload_duplicate_job_worker_and_final_ledger(monkeypatch, tmp_path):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'e2e.db').as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 10},
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    storage = VideoStorage(
        root=tmp_path / "media",
        max_size_bytes=32 * 1024 * 1024,
        min_free_space_bytes=0,
    )
    storage.root.mkdir(parents=True)
    source_video = tmp_path / "fixture.mp4"
    _generate_short_mp4(source_video)
    video_bytes = source_video.read_bytes()

    def override_get_db():
        with factory() as session:
            yield session

    monkeypatch.setattr(api_routes, "VideoStorage", lambda: storage)
    monkeypatch.setattr(pipeline, "VideoStorage", lambda: storage)
    monkeypatch.setattr(pipeline, "get_session_factory", lambda: factory)
    monkeypatch.setattr(worker, "get_session_factory", lambda: factory)
    app.dependency_overrides[get_db] = override_get_db

    def fake_transcribe(
        video_id: int,
        session: Session,
        *,
        model_size: str,
        language: str | None = None,
    ):
        audio_dir = storage.root / "processed" / f"video_{video_id}" / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        (audio_dir / "speech_16khz_mono.wav").write_bytes(b"test-audio-placeholder")
        transcript_path = audio_dir / "transcript.json"
        write_json_atomic(
            transcript_path,
            {"language": "en", "segments": []},
        )
        video = session.get(Video, video_id)
        metadata = dict(video.metadata_json or {})
        metadata["transcription"] = {
            "status": "completed",
            "model": model_size,
            "language": "en",
            "transcript_path": transcript_path.relative_to(storage.root).as_posix(),
        }
        video.metadata_json = metadata
        session.commit()

    def fake_analyze(video_id: int, session: Session):
        video = session.get(Video, video_id)
        transcript_relative = video.metadata_json["transcription"]["transcript_path"]
        analysis_path = (storage.root / transcript_relative).parent / "transcript_analysis.json"
        write_json_atomic(analysis_path, {"analyzer": "e2e-fixture", "segment_count": 0})
        metadata = dict(video.metadata_json or {})
        metadata["transcript_analysis"] = {
            "status": "completed",
            "analysis_path": analysis_path.relative_to(storage.root).as_posix(),
            "segment_count": 0,
        }
        video.metadata_json = metadata
        session.commit()
        return {"segment_count": 0}

    def fake_chunks(
        video_id: int,
        _frame_dir: Path,
        _frame_count: int,
        _fps: float,
        job_id: int | None = None,
        worker_limit: int | None = None,
        frame_artifact_records: list[dict[str, object]] | None = None,
    ):
        output = storage.root / "processed" / f"video_{video_id}" / "zone_analysis"
        output.mkdir(parents=True, exist_ok=True)
        path = output / "chunk_0000.json"
        write_json_atomic(path, {"chunk_index": 0, "frames": 1})
        return [
            {
                "status": "completed",
                "zone_analysis_path": path.relative_to(storage.root).as_posix(),
                "errors": [],
            }
        ]

    monkeypatch.setattr(pipeline, "transcribe_video", fake_transcribe)
    monkeypatch.setattr(api_routes, "analyze_stored_transcript", fake_analyze)
    monkeypatch.setattr(pipeline, "_run_multimodal_chunks", fake_chunks)

    try:
        with TestClient(app) as client:
            uploaded = client.post(
                "/api/v1/videos/upload",
                files={"file": ("fixture.mp4", video_bytes, "video/mp4")},
            )
            assert uploaded.status_code == 201
            uploaded_body = uploaded.json()
            video_id = uploaded_body["id"]
            assert uploaded_body["duration_ms"] >= 1500
            assert uploaded_body["metadata_json"]["media_probe"]["has_audio"] is True

            duplicate = client.post(
                "/api/v1/videos/upload",
                files={"file": ("renamed-copy.mp4", video_bytes, "video/mp4")},
            )
            assert duplicate.status_code == 200
            assert duplicate.json()["id"] == video_id
            assert len(list(storage.root.glob("*.mp4"))) == 1

        # A fresh TestClient simulates the API process restarting after durable enqueue.
        with TestClient(app) as client:
            queued = client.post(f"/api/v1/videos/{video_id}/process")
            assert queued.status_code == 202
            job_id = queued.json()["job_id"]
            assert queued.json()["created"] is False

            assert worker.run_once("e2e-worker", lease_seconds=30)

            status_response = client.get(f"/api/v1/videos/{video_id}/processing")
            assert status_response.status_code == 200
            status_body = status_response.json()
            assert status_body["video_status"] == "needs_review"
            assert status_body["processing"]["status"] == "completed_needs_review"
            assert status_body["job"]["job_id"] == job_id
            assert status_body["job"]["status"] == "completed"
            assert {stage["stage"] for stage in status_body["job"]["stages"]} == {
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
            }
            assert all(
                stage["status"] in {"completed", "partial"}
                and (
                    stage["stage"]
                    not in {
                        "learning_orchestration",
                        "backtest_validation",
                        "auto_self_learning",
                    }
                    or stage["status"] == "partial"
                )
                for stage in status_body["job"]["stages"]
            )

            ledger_path = (
                storage.root / "processed" / f"video_{video_id}" / "observation_ledger.json"
            )
            assert ledger_path.is_file()
            strategy_report_path = (
                storage.root / "processed" / f"video_{video_id}" / "strategy_research.json"
            )
            assert strategy_report_path.is_file()
            strategy_report = json.loads(strategy_report_path.read_text(encoding="utf-8"))
            assert strategy_report["status"] == "research_only"
            assert strategy_report["safety"]["live_execution_enabled"] is False
            assert storage.verify_integrity(
                uploaded_body["storage_uri"],
                uploaded_body["sha256"],
            )

            with factory() as session:
                assert len(session.scalars(select(Video)).all()) == 1
                assert len(session.scalars(select(VideoSource)).all()) == 1
                assert len(session.scalars(select(VideoProcessingJob)).all()) == 1
                assert (
                    len(
                        session.scalars(
                            select(VideoProcessingStage).where(
                                VideoProcessingStage.job_id == job_id
                            )
                        ).all()
                    )
                    == 12
                )
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_corrupt_mp4_is_rejected_by_real_ffprobe(monkeypatch, tmp_path):
    if not shutil.which("ffprobe"):
        pytest.skip("FFprobe is required for corrupt-media validation integration test.")
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    storage = VideoStorage(root=tmp_path / "media", min_free_space_bytes=0)

    def override_get_db():
        with Session(engine, expire_on_commit=False) as session:
            yield session

    monkeypatch.setattr(api_routes, "VideoStorage", lambda: storage)
    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/videos/upload",
                files={"file": ("broken.mp4", b"this-is-not-an-mp4", "video/mp4")},
            )
        assert response.status_code == 422
        assert list(storage.root.iterdir()) == []
        with Session(engine) as session:
            assert session.scalars(select(Video)).all() == []
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_worker_process_interruption_leaves_expiring_lease_for_recovery(monkeypatch, tmp_path):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'interruption.db').as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 10},
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        source = VideoSource(
            source_type="upload",
            source_uri="upload-sha256://interrupted",
            title="Interrupted",
            metadata_json={},
        )
        session.add(source)
        session.flush()
        video = Video(
            source_id=source.id,
            title="Interrupted",
            status="stored",
            storage_uri="local-video://interrupted.mp4",
            sha256=hashlib.sha256(b"interrupted").hexdigest(),
            metadata_json={},
        )
        session.add(video)
        session.flush()
        from trading_intelligence.video.job_queue import enqueue_video_processing

        job, _ = enqueue_video_processing(session, video.id)
        session.commit()
        job_id = job.id

    monkeypatch.setattr(worker, "get_session_factory", lambda: factory)

    def crash(_video_id: int):
        raise SystemExit(137)

    try:
        with pytest.raises(SystemExit):
            worker.run_once(
                "crashed-worker",
                lease_seconds=5,
                process_function=crash,
            )

        with factory() as session:
            crashed_job = session.get(VideoProcessingJob, job_id)
            assert crashed_job.status == "running"
            assert crashed_job.lease_owner == "crashed-worker"

        with factory() as session:
            recovered = claim_next_video_job(
                session,
                "replacement-worker",
                lease_seconds=30,
                now=datetime.now(UTC) + timedelta(seconds=10),
            )
            assert recovered is not None
            assert recovered.id == job_id
            assert recovered.attempts == 2
            assert recovered.lease_owner == "replacement-worker"
    finally:
        engine.dispose()


def test_large_video_storage_reads_stream_in_bounded_chunks(tmp_path):
    class GeneratedStream:
        def __init__(self, total_bytes: int):
            self.remaining = total_bytes
            self.request_sizes = []

        def read(self, size: int = -1) -> bytes:
            self.request_sizes.append(size)
            if self.remaining <= 0:
                return b""
            amount = min(size, self.remaining)
            self.remaining -= amount
            return b"x" * amount

    total_bytes = 12 * 1024 * 1024
    stream = GeneratedStream(total_bytes)
    storage = VideoStorage(
        root=tmp_path,
        max_size_bytes=16 * 1024 * 1024,
        min_free_space_bytes=0,
    )
    stored = storage.save_stream(stream, "large.mkv")

    assert stored.size_bytes == total_bytes
    assert all(size == 1024 * 1024 for size in stream.request_sizes)
    assert storage.verify_integrity(stored.uri, hashlib.sha256(b"x" * total_bytes).hexdigest())


def test_real_mkv_mov_silent_and_variable_frame_rate_media_are_validated(monkeypatch, tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and FFprobe are required for media-format integration tests.")

    base_mp4 = tmp_path / "with-audio.mp4"
    _generate_short_mp4(base_mp4)
    mkv = tmp_path / "remuxed.mkv"
    mov = tmp_path / "remuxed.mov"
    silent = tmp_path / "silent.mp4"
    variable_rate = tmp_path / "variable-rate.mp4"

    for output in (mkv, mov):
        result = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(base_mp4),
                "-c",
                "copy",
                "-y",
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=45,
        )
        assert result.returncode == 0, result.stderr

    commands = [
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:r=10:d=2",
            "-an",
            "-c:v",
            "mpeg4",
            "-q:v",
            "5",
            "-y",
            str(silent),
        ],
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=30:duration=2",
            "-vf",
            "select='not(mod(n,2))+not(mod(n,7))'",
            "-fps_mode",
            "vfr",
            "-an",
            "-c:v",
            "mpeg4",
            "-q:v",
            "5",
            "-y",
            str(variable_rate),
        ],
    ]
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True, timeout=45)
        assert result.returncode == 0, result.stderr

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'formats.db').as_posix()}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    storage = VideoStorage(
        root=tmp_path / "media",
        max_size_bytes=16 * 1024 * 1024,
        min_free_space_bytes=0,
    )

    def override_get_db():
        with Session(engine, expire_on_commit=False) as session:
            yield session

    monkeypatch.setattr(api_routes, "VideoStorage", lambda: storage)
    app.dependency_overrides[get_db] = override_get_db
    try:
        cases = [
            (mkv, "video/x-matroska", True),
            (mov, "video/quicktime", True),
            (silent, "video/mp4", False),
            (variable_rate, "video/mp4", False),
        ]
        with TestClient(app) as client:
            results = []
            for path, content_type, has_audio in cases:
                response = client.post(
                    "/api/v1/videos/upload",
                    files={"file": (path.name, path.read_bytes(), content_type)},
                )
                assert response.status_code == 201, response.text
                probe = response.json()["metadata_json"]["media_probe"]
                assert probe["has_audio"] is has_audio
                assert probe["duration_ms"] > 0
                assert probe["video"]["fps"] > 0
                results.append(response.json())

        assert len({item["id"] for item in results}) == 4
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
