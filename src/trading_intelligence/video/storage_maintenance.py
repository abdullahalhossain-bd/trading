"""Auditable dry-run-first cleanup for stale and orphaned local video artifacts."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from trading_intelligence.database.models.video import Video
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob
from trading_intelligence.database.session import get_session_factory
from trading_intelligence.video.storage import ALLOWED_VIDEO_SUFFIXES, VideoStorage


def find_orphaned_storage(
    session: Session,
    storage_root: Path,
    *,
    older_than_hours: float = 24,
    now: datetime | None = None,
    include_unreferenced_sources: bool = False,
) -> list[dict]:
    if older_than_hours < 1:
        raise ValueError("older_than_hours must be at least 1.")
    root = storage_root.resolve()
    if not root.is_dir():
        return []
    current = now or datetime.now(UTC)
    cutoff = current.timestamp() - older_than_hours * 3600

    videos = list(session.scalars(select(Video)).all())
    video_ids = {video.id for video in videos}
    referenced_sources = {
        Path(video.storage_uri.removeprefix("local-video://")).name
        for video in videos
        if video.storage_uri and video.storage_uri.startswith("local-video://")
    }
    # Even an expired lease may still have a stalled original process writing.
    # Cleanup is intentionally more conservative than job reclamation.
    active_video_ids = {
        job.video_id
        for job in session.scalars(
            select(VideoProcessingJob).where(VideoProcessingJob.status == "running")
        ).all()
    }

    def belongs_to_active_video(relative_path: Path) -> bool:
        return any(
            part.startswith("video_")
            and part.removeprefix("video_").isdigit()
            and int(part.removeprefix("video_")) in active_video_ids
            for part in relative_path.parts
        )

    candidates: list[dict] = []
    for path in root.rglob("*"):
        try:
            resolved = path.resolve()
            if resolved == root or root not in resolved.parents:
                continue
            if path.stat().st_mtime > cutoff:
                continue
        except OSError:
            continue

        relative = path.relative_to(root)
        if path.is_dir() and path.name.startswith(".ffmpeg_chunk_"):
            if belongs_to_active_video(relative):
                continue
            candidates.append(
                {
                    "path": relative.as_posix(),
                    "reason": "stale_ffmpeg_temporary_directory",
                    "size_bytes": None,
                    "deletable": True,
                }
            )
            continue

        if not path.is_file():
            continue

        if path.suffix == ".tmp" or path.name.startswith(".upload_"):
            if belongs_to_active_video(relative):
                continue
            candidates.append(
                {
                    "path": relative.as_posix(),
                    "reason": "stale_temporary_file",
                    "size_bytes": path.stat().st_size,
                    "deletable": True,
                }
            )
            continue

        if relative.parent == Path(".") and path.suffix.lower() in ALLOWED_VIDEO_SUFFIXES:
            if path.name not in referenced_sources:
                candidates.append(
                    {
                        "path": relative.as_posix(),
                        "reason": "unreferenced_original_video",
                        "size_bytes": path.stat().st_size,
                        "deletable": include_unreferenced_sources,
                    }
                )

    processed_root = root / "processed"
    if processed_root.is_dir():
        for directory in processed_root.glob("video_*"):
            suffix = directory.name.removeprefix("video_")
            if not directory.is_dir() or not suffix.isdigit():
                continue
            video_id = int(suffix)
            if video_id in video_ids or video_id in active_video_ids:
                continue
            try:
                if directory.stat().st_mtime > cutoff:
                    continue
                file_paths = [item for item in directory.rglob("*") if item.is_file()]
                if any(item.stat().st_mtime > cutoff for item in file_paths):
                    continue
                size = sum(item.stat().st_size for item in file_paths)
            except OSError:
                continue
            candidates.append(
                {
                    "path": directory.relative_to(root).as_posix(),
                    "reason": "orphaned_video_processing_directory",
                    "size_bytes": size,
                    "deletable": True,
                }
            )
    return sorted(candidates, key=lambda item: item["path"])


def cleanup_orphaned_storage(
    session: Session,
    storage_root: Path,
    *,
    older_than_hours: float = 24,
    apply: bool = False,
    include_unreferenced_sources: bool = False,
) -> dict:
    candidates = find_orphaned_storage(
        session,
        storage_root,
        older_than_hours=older_than_hours,
        include_unreferenced_sources=include_unreferenced_sources,
    )
    deleted = []
    if apply:
        root = storage_root.resolve()
        for candidate in candidates:
            if not candidate["deletable"]:
                continue
            path = (root / candidate["path"]).resolve()
            if root not in path.parents:
                continue
            if path.is_dir():
                shutil.rmtree(path)
            elif path.is_file():
                path.unlink()
            deleted.append(candidate["path"])
    return {
        "mode": "apply" if apply else "dry_run",
        "candidate_count": len(candidates),
        "deleted_count": len(deleted),
        "deleted": deleted,
        "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and clean orphaned local video storage.")
    parser.add_argument("--older-than-hours", type=float, default=24)
    parser.add_argument("--apply", action="store_true", help="Actually delete approved candidates.")
    parser.add_argument(
        "--include-unreferenced-sources",
        action="store_true",
        help="Allow deletion of unreferenced original media files.",
    )
    args = parser.parse_args()

    storage = VideoStorage()
    factory = get_session_factory()
    with factory() as session:
        report = cleanup_orphaned_storage(
            session,
            storage.root,
            older_than_hours=args.older_than_hours,
            apply=args.apply,
            include_unreferenced_sources=args.include_unreferenced_sources,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
