"""Durable stage checkpoints with content-addressed artifact verification."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from trading_intelligence.database.models.video_processing_stage import VideoProcessingStage


def write_json_atomic(path: Path, payload: Any) -> None:
    """Durably write JSON beside its destination, then atomically replace it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if hasattr(os, "O_DIRECTORY"):
            directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def fingerprint_for(stage_name: str, inputs: dict[str, Any]) -> str:
    payload = json.dumps(
        {"stage": stage_name, "inputs": inputs},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def collect_artifact_records(
    storage_root: Path,
    paths: list[Path],
) -> list[dict[str, Any]]:
    root = storage_root.resolve()
    files: set[Path] = set()
    for raw_path in paths:
        path = raw_path.resolve()
        if path != root and root not in path.parents:
            raise ValueError("Stage artifact path escapes the configured storage root.")
        if path.is_dir():
            files.update(item for item in path.rglob("*") if item.is_file())
        elif path.is_file():
            files.add(path)
        else:
            raise FileNotFoundError(f"Stage artifact was not found: {path}")

    records = []
    for path in sorted(files):
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    if not records:
        raise ValueError("A completed stage must persist at least one verifiable artifact.")
    return records


def verify_artifact_records(
    storage_root: Path,
    records: list[dict[str, Any]],
) -> bool:
    if not isinstance(records, list) or not records:
        return False
    root = storage_root.resolve()
    for record in records:
        if not isinstance(record, dict):
            return False
        relative = record.get("path")
        if not isinstance(relative, str) or not relative:
            return False
        path = (root / relative).resolve()
        if path == root or root not in path.parents or not path.is_file():
            return False
        try:
            if path.stat().st_size != int(record.get("size_bytes", -1)):
                return False
            if _sha256_file(path) != record.get("sha256"):
                return False
        except (OSError, TypeError, ValueError):
            return False
    return True


def begin_stage(
    session: Session,
    job_id: int,
    stage_name: str,
    input_fingerprint: str,
    storage_root: Path,
) -> tuple[bool, dict[str, Any]]:
    """Return (should_execute, previous_result); reuse only verified stage outputs."""
    stage = session.scalar(
        select(VideoProcessingStage).where(
            VideoProcessingStage.job_id == job_id,
            VideoProcessingStage.stage_name == stage_name,
        )
    )
    if (
        stage is not None
        and stage.status == "completed"
        and stage.input_fingerprint == input_fingerprint
        and verify_artifact_records(storage_root, stage.output_artifacts or [])
    ):
        return False, dict(stage.result_json or {})

    now = datetime.now(UTC)
    if stage is None:
        stage = VideoProcessingStage(
            job_id=job_id,
            stage_name=stage_name,
            status="running",
            attempts=1,
            input_fingerprint=input_fingerprint,
            output_artifacts=[],
            result_json={},
            started_at=now,
        )
        session.add(stage)
    else:
        stage.status = "running"
        stage.attempts += 1
        stage.input_fingerprint = input_fingerprint
        stage.output_artifacts = []
        stage.result_json = {}
        stage.started_at = now
        stage.finished_at = None
        stage.last_error = None
    session.commit()
    return True, {}


def get_stage_artifact_records(
    session: Session,
    job_id: int,
    stage_name: str,
) -> list[dict[str, Any]]:
    """Return a copy of a completed stage's manifest after begin_stage verified it."""
    stage = session.scalar(
        select(VideoProcessingStage).where(
            VideoProcessingStage.job_id == job_id,
            VideoProcessingStage.stage_name == stage_name,
        )
    )
    if stage is None or stage.status != "completed":
        return []
    records = stage.output_artifacts or []
    return [dict(record) for record in records if isinstance(record, dict)]


def complete_stage(
    session: Session,
    job_id: int,
    stage_name: str,
    input_fingerprint: str,
    storage_root: Path,
    artifact_paths: list[Path],
    result_json: dict[str, Any] | None = None,
    status: str = "completed",
) -> VideoProcessingStage:
    if status not in {"completed", "partial"}:
        raise ValueError("Completed stage status must be completed or partial.")
    records = collect_artifact_records(storage_root, artifact_paths)
    stage = session.scalar(
        select(VideoProcessingStage).where(
            VideoProcessingStage.job_id == job_id,
            VideoProcessingStage.stage_name == stage_name,
        )
    )
    if stage is None or stage.status != "running":
        raise ValueError(f"Stage {stage_name} was not started for job {job_id}.")
    stage.status = status
    stage.input_fingerprint = input_fingerprint
    stage.output_artifacts = records
    stage.result_json = result_json or {}
    stage.finished_at = datetime.now(UTC)
    stage.last_error = None
    session.commit()
    return stage


def fail_stage(
    session: Session,
    job_id: int,
    stage_name: str,
    error: str,
) -> bool:
    stage = session.scalar(
        select(VideoProcessingStage).where(
            VideoProcessingStage.job_id == job_id,
            VideoProcessingStage.stage_name == stage_name,
        )
    )
    if stage is None:
        session.rollback()
        return False
    stage.status = "failed"
    stage.last_error = error[:4000]
    stage.finished_at = datetime.now(UTC)
    session.commit()
    return True


def get_stage_snapshot(session: Session, job_id: int) -> list[dict[str, Any]]:
    stages = list(
        session.scalars(
            select(VideoProcessingStage)
            .where(VideoProcessingStage.job_id == job_id)
            .order_by(VideoProcessingStage.id)
        ).all()
    )
    return [
        {
            "stage": stage.stage_name,
            "status": stage.status,
            "attempts": stage.attempts,
            "input_fingerprint": stage.input_fingerprint,
            "artifact_count": len(stage.output_artifacts or []),
            "last_error": stage.last_error,
            "started_at": stage.started_at.isoformat() if stage.started_at else None,
            "finished_at": stage.finished_at.isoformat() if stage.finished_at else None,
        }
        for stage in stages
    ]
