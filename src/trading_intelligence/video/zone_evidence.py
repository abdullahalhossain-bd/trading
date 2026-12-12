"""Evidence-first JSON records for chart zones observed in video frames."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "video_zone_evidence_v1"
SPEECH_CONTEXT_WINDOW_MS = 15_000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative_file(path: Path, root: Path) -> dict[str, Any]:
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    if resolved_root not in resolved_path.parents or not resolved_path.is_file():
        return {
            "status": "missing",
            "path": None,
            "sha256": None,
            "reason": "evidence_file_missing_or_outside_storage_root",
        }
    return {
        "status": "available",
        "path": resolved_path.relative_to(resolved_root).as_posix(),
        "sha256": _sha256(resolved_path),
        "reason": None,
    }


def build_zone_evidence_document(
    *,
    video_id: int,
    video_sha256: str | None,
    zone_events: list[dict[str, Any]],
    frame_dir: Path,
    storage_root: Path,
    transcript_segments: list[dict[str, Any]] | None = None,
    transcript_hypotheses: list[dict[str, Any]] | None = None,
    speech_window_ms: int = SPEECH_CONTEXT_WINDOW_MS,
) -> dict[str, Any]:
    """Create auditable zone evidence with frame hashes and nearby speech references.

    This function records observations only. It never upgrades model confidence,
    infers market time, or treats an AI explanation as verified ground truth.
    """
    if video_id < 1:
        raise ValueError("video_id must be positive.")
    if speech_window_ms < 0:
        raise ValueError("speech_window_ms cannot be negative.")

    speech = transcript_segments or []
    hypotheses = transcript_hypotheses or []
    speech_by_index: dict[int, dict[str, Any]] = {}
    used_speech_indices: set[int] = set()
    for position, segment in enumerate(speech):
        if not isinstance(segment, dict):
            continue
        text = segment.get("text") or segment.get("original_text")
        start_ms, end_ms = segment.get("start_ms"), segment.get("end_ms")
        if (
            not isinstance(text, str)
            or not text.strip()
            or type(start_ms) is not int
            or type(end_ms) is not int
            or start_ms < 0
            or end_ms < start_ms
        ):
            continue
        raw_index = segment.get("segment_index", position)
        segment_index = raw_index if type(raw_index) is int and raw_index >= 0 else position
        if segment_index in used_speech_indices:
            segment_index = position
        if segment_index in used_speech_indices:
            continue
        used_speech_indices.add(segment_index)
        speech_by_index[segment_index] = segment
    records: list[dict[str, Any]] = []
    for event in sorted(
        zone_events,
        key=lambda item: (int(item.get("timestamp_ms") or 0), int(item.get("event_id") or 0)),
    ):
        payload = event.get("payload") or {}
        zone = payload.get("zone") or {}
        if not isinstance(zone, dict):
            continue
        frame_index = payload.get("frame_index")
        if type(frame_index) is not int or frame_index < 1:
            frame_reference = {
                "status": "missing",
                "path": None,
                "sha256": None,
                "reason": "invalid_frame_index",
            }
        else:
            frame_reference = _safe_relative_file(
                frame_dir / f"frame_{frame_index:06d}.jpg",
                storage_root,
            )

        timestamp_ms = event.get("timestamp_ms")
        if type(timestamp_ms) is not int or timestamp_ms < 0:
            timestamp_ms = None
        nearby_speech = []
        if timestamp_ms is not None:
            for segment_index, segment in speech_by_index.items():
                start_ms, end_ms = segment["start_ms"], segment["end_ms"]
                if (
                    end_ms >= timestamp_ms - speech_window_ms
                    and start_ms <= timestamp_ms + speech_window_ms
                ):
                    nearby_speech.append(
                        {
                            "segment_index": segment_index,
                            "start_ms": start_ms,
                            "end_ms": end_ms,
                            "text": str(segment.get("text") or segment.get("original_text") or ""),
                        }
                    )

        speech_hypotheses = []
        if timestamp_ms is not None:
            for hypothesis in hypotheses:
                if not isinstance(hypothesis, dict):
                    continue
                hypothesis_index = hypothesis.get("segment_index")
                if type(hypothesis_index) is not int:
                    continue
                source_segment = speech_by_index.get(hypothesis_index)
                if source_segment is None:
                    continue
                speech_start, speech_end = (
                    source_segment.get("start_ms"),
                    source_segment.get("end_ms"),
                )
                if (
                    type(speech_start) is not int
                    or type(speech_end) is not int
                    or speech_end < speech_start
                    or speech_end < timestamp_ms - speech_window_ms
                    or speech_start > timestamp_ms + speech_window_ms
                ):
                    continue
                speech_hypotheses.append(
                    {
                        "segment_index": hypothesis_index,
                        "start_ms": speech_start,
                        "end_ms": speech_end,
                        "topic": hypothesis.get("topic"),
                        "summary": hypothesis.get("summary"),
                        "evidence_quote": hypothesis.get("evidence_quote"),
                        "uncertainty": hypothesis.get("uncertainty"),
                        "status": hypothesis.get("status", "research_only_unverified"),
                    }
                )

        zone_id = (
            f"video-{video_id}-event-{event.get('event_id')}"
            if event.get("event_id") is not None
            else f"video-{video_id}-frame-{frame_index}-zone-{len(records)}"
        )
        if frame_reference["status"] == "available":
            frame_reference["url"] = (
                f"/api/v1/videos/{video_id}/zone-evidence/frames/frame_{frame_index:06d}.jpg"
            )
        else:
            frame_reference["url"] = None

        records.append(
            {
                "zone_id": zone_id,
                "video_id": video_id,
                "video_sha256": video_sha256,
                "pattern_id": zone.get("pattern_id"),
                "pattern_name": zone.get("name") or zone.get("kind") or "unknown",
                "pattern_version": zone.get("pattern_version"),
                "zone_kind": zone.get("kind", "unknown"),
                "timestamp_ms": timestamp_ms,
                "timestamp_basis": payload.get("timestamp_basis", "video_playback_time"),
                "frame_index": frame_index,
                "frame_reference": frame_reference,
                "zone_coordinates": zone.get("coordinates"),
                "price_level": zone.get("price_level"),
                "price_range": zone.get("price_range"),
                "price_axis_candidates": zone.get("price_axis_candidates", []),
                "reasoning_summary": str(
                    zone.get("reasoning_summary") or zone.get("description") or ""
                ),
                "chart_context": str(payload.get("chart_context") or ""),
                "uncertain_items": payload.get("uncertain_items", []),
                "geometry_detector": payload.get("geometry_detector"),
                "geometry_candidate_count": payload.get("geometry_candidate_count", 0),
                "price_axis_mapping": payload.get("price_axis_mapping", {}),
                "supporting_evidence": zone.get("supporting_evidence", []),
                "contradicting_evidence": zone.get("contradicting_evidence", []),
                "assumptions": zone.get("assumptions", []),
                "trader_speech_evidence": nearby_speech,
                "trader_speech_hypotheses": speech_hypotheses,
                "speech_visual_fusion_status": (
                    "speech_hypothesis_available"
                    if speech_hypotheses
                    else "transcript_available_no_aligned_hypothesis"
                    if nearby_speech
                    else "no_aligned_speech_evidence"
                ),
                "fusion_decision": "not_assessed",
                "model": payload.get("ai_model"),
                "provider": payload.get("ai_provider"),
                "confidence": zone.get("confidence"),
                "intent_status": zone.get("intent_status", "unknown"),
                "observation_status": payload.get(
                    "interpretation_status", "unverified_ai_observation"
                ),
                "review_status": "pending_review",
                "verification": {
                    "frame_integrity": frame_reference["status"],
                    "price_calibration": zone.get("price_axis_mapping_status", "unverified"),
                    "market_time": "not_established",
                    "human_approved": False,
                },
                "source_event_id": event.get("event_id"),
                "memory_key": payload.get("memory_key"),
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "video_id": video_id,
        "video_sha256": video_sha256,
        "evidence_count": len(records),
        "evidence_status": "unverified_observations",
        "speech_context_window_ms": speech_window_ms,
        "records": records,
        "limitations": [
            "AI reasoning is an unverified explanation, not ground truth.",
            "Video playback timestamps are not market timestamps.",
            "Price-axis candidates require independent calibration and market verification.",
            (
                "Human corrections must be appended as versioned review events, "
                "not overwrite source evidence."
            ),
        ],
    }



def attach_human_corrections(
    document: dict[str, Any],
    review_events: list[dict[str, Any]],
    *,
    pipeline_version: str,
    source_archive_path: str | None = None,
) -> dict[str, Any]:
    """Attach latest reviewer corrections as provenance without mutating AI observations."""
    if not isinstance(pipeline_version, str) or not pipeline_version.strip():
        raise ValueError("pipeline_version must be a non-empty string.")
    result = dict(document)
    records = [dict(item) for item in document.get("records", []) if isinstance(item, dict)]
    latest: dict[str, dict[str, Any]] = {}
    for event in review_events:
        if not isinstance(event, dict):
            continue
        payload = event.get("payload") or {}
        if not isinstance(payload, dict) or payload.get("decision") != "corrected":
            continue
        zone_id = payload.get("zone_id")
        if isinstance(zone_id, str) and zone_id:
            latest[zone_id] = {
                **payload,
                "review_event_id": event.get("event_id"),
            }
    for record in records:
        correction_event = latest.get(record.get("zone_id"))
        if correction_event is None:
            continue
        record["human_correction"] = {
            "review_event_id": correction_event.get("review_event_id"),
            "review_version": correction_event.get("review_version"),
            "reviewer": correction_event.get("reviewer"),
            "rationale": correction_event.get("rationale"),
            "correction": correction_event.get("correction") or {},
            "source_evidence_sha256": correction_event.get("source_evidence_sha256"),
            "reanalysis_fingerprint": correction_event.get("reanalysis_fingerprint"),
            "status": "reprocessed_pending_human_approval",
        }
        record["review_status"] = "correction_reprocessed_needs_approval"
    result["records"] = records
    result["reanalysis"] = {
        "pipeline_version": pipeline_version,
        "correction_count": len(latest),
        "status": "corrections_attached" if latest else "no_corrections",
        "source_archive_path": source_archive_path,
    }
    return result



def archive_zone_evidence(
    source_path: Path,
    archive_dir: Path,
    *,
    expected_sha256: str,
) -> Path:
    """Preserve the exact source evidence bytes before a correction reanalysis overwrites it."""
    if (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or any(character not in "0123456789abcdef" for character in expected_sha256)
    ):
        raise ValueError("expected_sha256 must be a lowercase SHA-256 hex digest.")
    archive_dir.mkdir(parents=True, exist_ok=True)
    destination = archive_dir / f"zone_evidence_{expected_sha256}.json"
    if destination.exists():
        if _sha256(destination) != expected_sha256:
            raise ValueError("Archived zone evidence failed its SHA-256 integrity check.")
        return destination
    if not source_path.is_file() or _sha256(source_path) != expected_sha256:
        raise ValueError("Source zone evidence is missing or no longer matches the reviewed hash.")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=archive_dir,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(source_path.read_bytes())
            temporary_path = Path(temporary.name)
        if _sha256(temporary_path) != expected_sha256:
            raise ValueError("Zone evidence archive failed its SHA-256 integrity check.")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return destination
