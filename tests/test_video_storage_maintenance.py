import os
from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.video.job_queue import enqueue_video_processing
from trading_intelligence.video.storage_maintenance import cleanup_orphaned_storage


def test_storage_cleanup_is_dry_run_first_and_preserves_originals_by_default(tmp_path):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    root = tmp_path / "storage"
    processed = root / "processed"
    active_dir = processed / "video_1"
    orphan_dir = processed / "video_999"
    active_dir.mkdir(parents=True)
    orphan_dir.mkdir(parents=True)
    (active_dir / "keep.json").write_text("active", encoding="utf-8")
    active_temp_dir = active_dir / ".ffmpeg_chunk_active"
    active_temp_dir.mkdir()
    (active_temp_dir / "chunk.jpg").write_bytes(b"active-frame")
    (orphan_dir / "orphan.json").write_text("orphan", encoding="utf-8")
    stale_temp = root / ".upload_stale.tmp"
    stale_temp.write_bytes(b"temporary")
    original = root / "orphan.mp4"
    original.write_bytes(b"original")
    tracked = root / "tracked.mp4"
    tracked.write_bytes(b"tracked")
    old_timestamp = (datetime.now(UTC) - timedelta(days=3)).timestamp()
    for path in [orphan_dir / "orphan.json", stale_temp, original]:
        os.utime(path, (old_timestamp, old_timestamp))
    os.utime(orphan_dir, (old_timestamp, old_timestamp))
    os.utime(active_temp_dir, (old_timestamp, old_timestamp))

    try:
        with Session(engine, expire_on_commit=False) as session:
            source = VideoSource(
                source_type="upload",
                source_uri="local-video://tracked.mp4",
                title="Tracked",
                metadata_json={},
            )
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                title="Tracked",
                status="processing",
                storage_uri="local-video://tracked.mp4",
                metadata_json={},
            )
            session.add(video)
            session.flush()
            job, _ = enqueue_video_processing(session, video.id)
            job.status = "running"
            job.lease_expires_at = datetime.now(UTC) + timedelta(hours=1)
            session.commit()

            dry_run = cleanup_orphaned_storage(
                session, root, older_than_hours=24, apply=False
            )
            reasons = {item["reason"] for item in dry_run["candidates"]}
            assert dry_run["mode"] == "dry_run"
            assert "stale_temporary_file" in reasons
            assert "orphaned_video_processing_directory" in reasons
            assert "unreferenced_original_video" in reasons
            assert stale_temp.exists()
            assert orphan_dir.exists()
            assert original.exists()
            assert tracked.exists()
            assert active_dir.exists()
            assert active_temp_dir.exists()

            applied = cleanup_orphaned_storage(
                session, root, older_than_hours=24, apply=True
            )
            assert applied["deleted_count"] == 2
            assert not stale_temp.exists()
            assert not orphan_dir.exists()
            assert original.exists()
            assert tracked.exists()
            assert active_dir.exists()

            cleanup_orphaned_storage(
                session,
                root,
                older_than_hours=24,
                apply=True,
                include_unreferenced_sources=True,
            )
            assert not original.exists()
    finally:
        engine.dispose()
