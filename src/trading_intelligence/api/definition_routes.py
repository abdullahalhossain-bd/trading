from __future__ import annotations

import hashlib
import json
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from trading_intelligence.api.routes import require_zone_reviewer
from trading_intelligence.database.models import (
    DefinitionApproval,
    DefinitionCandidate,
    DefinitionEvidence,
    DefinitionExample,
    DefinitionValidationRun,
    SpeakerProfile,
)
from trading_intelligence.database.session import get_db
from trading_intelligence.learning.definition_learning import (
    CONCEPT_DIMENSIONS,
    calculate_validation_metrics,
    classify_bos_exception,
)

router = APIRouter(prefix="/api/v1", tags=["definition-learning"])


class ValidationExampleInput(BaseModel):
    detected: bool
    ground_truth: bool
    sample_id: str = Field(min_length=1, max_length=128)
    timeframe: str | None = Field(default=None, max_length=16)
    trend_context: str | None = Field(default=None, max_length=32)


class DefinitionValidationInput(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=128)
    timeframe: str | None = Field(default=None, max_length=16)
    examples: list[ValidationExampleInput] = Field(min_length=1, max_length=10000)


class DefinitionApprovalInput(BaseModel):
    notes: str = Field(default="", max_length=4000)


class DefinitionConsolidationInput(BaseModel):
    concept_key: str = Field(min_length=2, max_length=48)
    video_ids: list[int] = Field(min_length=2, max_length=50)


@router.get("/definitions/concepts")
def list_definition_concepts() -> dict:
    return {
        "concepts": [
            {"concept_key": key, "required_dimensions": list(dimensions)}
            for key, dimensions in CONCEPT_DIMENSIONS.items()
        ],
        "learning_policy": {
            "bare_concept_mentions_are_ignored": True,
            "source_quotes_are_preserved": True,
            "candidate_status": "research_candidate",
            "production_requires_validation_and_human_approval": True,
        },
    }


@router.get("/definitions")
def list_definition_candidates(
    concept_key: str | None = Query(default=None, max_length=48),
    video_id: int | None = Query(default=None, ge=1),
    status: str | None = Query(default=None, max_length=32),
    session: Session = Depends(get_db),
) -> list[dict]:
    statement = select(DefinitionCandidate).order_by(
        DefinitionCandidate.concept_key,
        DefinitionCandidate.source_video_id,
        DefinitionCandidate.version_number.desc(),
    )
    if concept_key:
        statement = statement.where(DefinitionCandidate.concept_key == concept_key.casefold())
    if video_id is not None:
        statement = statement.where(DefinitionCandidate.source_video_id == video_id)
    if status:
        statement = statement.where(DefinitionCandidate.status == status)
    return [_candidate_dict(item) for item in session.scalars(statement).all()]


@router.get("/definitions/{definition_id}")
def get_definition_candidate(definition_id: int, session: Session = Depends(get_db)) -> dict:
    candidate = session.get(DefinitionCandidate, definition_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Definition candidate not found.")
    result = _candidate_dict(candidate)
    result["evidence"] = [
        _evidence_dict(item)
        for item in session.scalars(
            select(DefinitionEvidence)
            .where(DefinitionEvidence.definition_id == definition_id)
            .order_by(DefinitionEvidence.source_video_id, DefinitionEvidence.start_ms)
        ).all()
    ]
    result["examples"] = [
        _example_dict(item)
        for item in session.scalars(
            select(DefinitionExample)
            .where(DefinitionExample.definition_id == definition_id)
            .order_by(DefinitionExample.start_ms, DefinitionExample.id)
        ).all()
    ]
    result["validation_runs"] = [
        _validation_dict(item)
        for item in session.scalars(
            select(DefinitionValidationRun)
            .where(DefinitionValidationRun.definition_id == definition_id)
            .order_by(DefinitionValidationRun.created_at.desc())
        ).all()
    ]
    return result


@router.get("/definitions/{definition_id}/evidence")
def list_definition_evidence(definition_id: int, session: Session = Depends(get_db)) -> list[dict]:
    _require_candidate(session, definition_id)
    evidence = session.scalars(
        select(DefinitionEvidence)
        .where(DefinitionEvidence.definition_id == definition_id)
        .order_by(DefinitionEvidence.source_video_id, DefinitionEvidence.start_ms)
    ).all()
    return [_evidence_dict(item) for item in evidence]


@router.get("/definitions/{definition_id}/examples")
def list_definition_examples(definition_id: int, session: Session = Depends(get_db)) -> list[dict]:
    _require_candidate(session, definition_id)
    examples = session.scalars(
        select(DefinitionExample)
        .where(DefinitionExample.definition_id == definition_id)
        .order_by(DefinitionExample.start_ms, DefinitionExample.id)
    ).all()
    return [_example_dict(item) for item in examples]


@router.get("/definitions/{definition_id}/versions")
def list_definition_versions(definition_id: int, session: Session = Depends(get_db)) -> list[dict]:
    candidate = _require_candidate(session, definition_id)
    versions = session.scalars(
        select(DefinitionCandidate)
        .where(
            DefinitionCandidate.concept_key == candidate.concept_key,
            DefinitionCandidate.source_video_id == candidate.source_video_id,
        )
        .order_by(DefinitionCandidate.version_number)
    ).all()
    return [_candidate_dict(item) for item in versions]


@router.post("/definitions/{definition_id}/validate", status_code=201)
def validate_definition_candidate(
    definition_id: int,
    payload: DefinitionValidationInput,
    session: Session = Depends(get_db),
) -> dict:
    candidate = _require_candidate(session, definition_id)
    if candidate.status in {"approved", "deprecated"}:
        raise HTTPException(
            status_code=409, detail="Approved or deprecated definitions are immutable."
        )
    labelled_examples = [item.model_dump() for item in payload.examples]
    try:
        metrics = calculate_validation_metrics(labelled_examples)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    dataset_manifest = sorted(labelled_examples, key=lambda item: item["sample_id"])
    dataset_sha256 = hashlib.sha256(
        json.dumps(dataset_manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    run = DefinitionValidationRun(
        definition_id=definition_id,
        dataset_id=payload.dataset_id,
        dataset_sha256=dataset_sha256,
        timeframe=payload.timeframe,
        sample_count=metrics["sample_count"],
        positive_count=metrics["positive_count"],
        negative_count=metrics["negative_count"],
        metrics=metrics,
        status=metrics["status"],
    )
    session.add(run)
    candidate.status = (
        "validated_pending_approval" if metrics["status"] == "passed" else "research_candidate"
    )
    session.commit()
    session.refresh(run)
    return _validation_dict(run)


@router.post("/definitions/{definition_id}/approve")
def approve_definition_candidate(
    definition_id: int,
    payload: DefinitionApprovalInput,
    session: Session = Depends(get_db),
    reviewer_token: str | None = Header(default=None, alias="X-Reviewer-Token"),
) -> dict:
    candidate = _require_candidate(session, definition_id)
    reviewer_identity = require_zone_reviewer(reviewer_token)
    latest = session.scalar(
        select(DefinitionValidationRun)
        .where(DefinitionValidationRun.definition_id == definition_id)
        .order_by(DefinitionValidationRun.created_at.desc())
        .limit(1)
    )
    stratified = (latest.metrics or {}).get("stratified_metrics", {}) if latest else {}
    strata_passed = bool(stratified) and all(
        item.get("status") == "passed" for item in stratified.values()
    )
    strata_contextual = bool(stratified) and not any("unspecified" in key for key in stratified)
    if latest is None or latest.status != "passed" or not strata_passed or not strata_contextual:
        raise HTTPException(
            status_code=409,
            detail=(
                "Approval requires a passing labelled validation run with adequately "
                "represented timeframe and trend-context strata."
            ),
        )
    if candidate.concept_key == "bos":
        required_dimensions = {
            "swing_reference",
            "break_direction",
            "break_basis",
            "timeframe",
            "trend_context",
            "exceptions",
        }
        missing_dimensions = [
            key
            for key in sorted(required_dimensions)
            if key not in candidate.dimensions
            or candidate.dimensions[key] is None
            or (key != "exceptions" and not candidate.dimensions[key])
        ]
        if missing_dimensions:
            raise HTTPException(
                status_code=409,
                detail="BOS definition is missing required dimensions: "
                + ", ".join(missing_dimensions),
            )
        dimensions = candidate.dimensions or {}
        if dimensions.get("break_basis") != "candle_close":
            raise HTTPException(
                status_code=409,
                detail=(
                    "BOS approval requires a candle-close break rule; "
                    "wick-based BOS definitions are not executable by this detector."
                ),
            )
        if dimensions.get("break_direction") not in {"upward", "downward"}:
            raise HTTPException(
                status_code=409,
                detail="BOS approval requires one unambiguous break direction.",
            )
        raw_swing_reference = dimensions.get("swing_reference")
        swing_reference = (
            raw_swing_reference.casefold() if isinstance(raw_swing_reference, str) else ""
        )
        expected_swing = "high" if dimensions["break_direction"] == "upward" else "low"
        if expected_swing not in swing_reference or not any(
            token in swing_reference for token in ("swing", "pivot", "previous")
        ):
            raise HTTPException(
                status_code=409,
                detail="BOS swing reference must match the learned break direction.",
            )
        supported_contexts = {
            "bullish",
            "uptrend",
            "bearish",
            "downtrend",
            "range",
            "ranging",
            "mixed",
            "mixed_or_insufficient",
            "neutral",
        }
        if not set(map(str.casefold, dimensions.get("trend_context", []))) <= supported_contexts:
            raise HTTPException(
                status_code=409,
                detail="BOS trend context contains unsupported or ambiguous values.",
            )
        if any(classify_bos_exception(item) is None for item in candidate.exceptions or []):
            raise HTTPException(
                status_code=409,
                detail="BOS approval is blocked until all learned exceptions are enforceable by the detector.",
            )
    candidate.status = "approved"
    approval = DefinitionApproval(
        definition_id=definition_id,
        reviewer=reviewer_identity,
        decision="approved",
        notes=payload.notes,
    )
    session.add(approval)
    session.commit()
    return {
        "definition_id": definition_id,
        "status": candidate.status,
        "reviewer": approval.reviewer,
        "decision": approval.decision,
        "validation_run_id": latest.id,
    }


@router.post("/definitions/{definition_id}/deprecate")
def deprecate_definition_candidate(
    definition_id: int,
    payload: DefinitionApprovalInput,
    session: Session = Depends(get_db),
    reviewer_token: str | None = Header(default=None, alias="X-Reviewer-Token"),
) -> dict:
    candidate = _require_candidate(session, definition_id)
    reviewer_identity = require_zone_reviewer(reviewer_token)
    candidate.status = "deprecated"
    session.add(
        DefinitionApproval(
            definition_id=definition_id,
            reviewer=reviewer_identity,
            decision="deprecated",
            notes=payload.notes,
        )
    )
    session.commit()
    return {"definition_id": definition_id, "status": candidate.status}


@router.post("/definitions/consolidate", status_code=201)
def consolidate_verified_speaker_definitions(
    payload: DefinitionConsolidationInput, session: Session = Depends(get_db)
) -> dict:
    """Consolidate source-video candidates only for one verified cross-video speaker."""
    concept_key = payload.concept_key.casefold()
    if concept_key not in CONCEPT_DIMENSIONS:
        raise HTTPException(status_code=422, detail="Unsupported trading concept.")
    video_ids = sorted(set(payload.video_ids))
    if len(video_ids) != len(payload.video_ids):
        raise HTTPException(status_code=422, detail="video_ids must be unique.")
    candidates: list[DefinitionCandidate] = []
    for video_id in video_ids:
        video_candidates = session.scalars(
            select(DefinitionCandidate)
            .where(
                DefinitionCandidate.concept_key == concept_key,
                DefinitionCandidate.source_video_id == video_id,
                DefinitionCandidate.status != "deprecated",
            )
            .order_by(DefinitionCandidate.version_number.desc())
        ).all()
        candidate = next(
            (
                item
                for item in video_candidates
                if not (item.conditions or {}).get("is_cross_video_synthesis")
            ),
            None,
        )
        if candidate is None:
            raise HTTPException(
                status_code=404,
                detail=f"No {concept_key} candidate found for video {video_id}.",
            )
        candidates.append(candidate)
    speaker_ids = {item.source_speaker_id for item in candidates}
    if len(speaker_ids) != 1 or None in speaker_ids:
        raise HTTPException(
            status_code=409,
            detail="Candidates must all be attributed to the same verified speaker.",
        )
    speaker_id = next(iter(speaker_ids))
    profile = session.get(SpeakerProfile, speaker_id)
    if (
        profile is None
        or profile.identity_status != "verified"
        or profile.cross_video_link_allowed is not True
    ):
        raise HTTPException(
            status_code=409,
            detail="Cross-video definition learning requires a verified, link-enabled speaker profile.",
        )
    merged_dimensions: dict[str, Any] = {}
    conflicts: dict[str, list[Any]] = {}
    dimension_keys = set().union(*(item.dimensions.keys() for item in candidates))
    for key in sorted(dimension_keys):
        values_by_json = {}
        for candidate in candidates:
            if key in candidate.dimensions:
                value = candidate.dimensions[key]
                values_by_json[json.dumps(value, sort_keys=True, ensure_ascii=False)] = value
        values = list(values_by_json.values())
        if len(values) == 1:
            merged_dimensions[key] = values[0]
        elif values:
            merged_dimensions[key] = values
            conflicts[key] = values
    merged_exceptions = sorted(
        {str(value) for candidate in candidates for value in (candidate.exceptions or [])}
    )
    source_hashes = sorted(item.definition_hash for item in candidates)
    hash_payload = {
        "concept_key": concept_key,
        "speaker_id": speaker_id,
        "source_video_ids": video_ids,
        "source_definition_hashes": source_hashes,
        "dimensions": merged_dimensions,
        "exceptions": merged_exceptions,
    }
    definition_hash = hashlib.sha256(
        json.dumps(hash_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    anchor_video_id = video_ids[0]
    existing = session.scalar(
        select(DefinitionCandidate).where(
            DefinitionCandidate.concept_key == concept_key,
            DefinitionCandidate.source_video_id == anchor_video_id,
            DefinitionCandidate.definition_hash == definition_hash,
        )
    )
    if existing is not None:
        return {
            **_candidate_dict(existing),
            "source_video_ids": video_ids,
            "cross_video_conflicts": conflicts,
            "idempotent_reuse": True,
        }
    latest_version = (
        session.scalar(
            select(DefinitionCandidate.version_number)
            .where(
                DefinitionCandidate.concept_key == concept_key,
                DefinitionCandidate.source_video_id == anchor_video_id,
            )
            .order_by(DefinitionCandidate.version_number.desc())
            .limit(1)
        )
        or 0
    )
    consolidated = DefinitionCandidate(
        concept_key=concept_key,
        version_number=latest_version + 1,
        source_video_id=anchor_video_id,
        source_speaker_id=speaker_id,
        status="research_candidate",
        summary=(
            f"Cross-video {concept_key.upper()} synthesis from {len(video_ids)} videos; "
            "conflicts retained for review, not auto-resolved."
        ),
        conditions={
            "cross_video_conflicts": conflicts,
            "is_cross_video_synthesis": True,
            "source_video_ids": video_ids,
        },
        exceptions=merged_exceptions,
        dimensions=merged_dimensions,
        evidence_count=sum(item.evidence_count for item in candidates),
        definition_hash=definition_hash,
        confidence=min(item.confidence for item in candidates),
    )
    session.add(consolidated)
    session.flush()
    for source_candidate in candidates:
        evidence_rows = session.scalars(
            select(DefinitionEvidence).where(
                DefinitionEvidence.definition_id == source_candidate.id
            )
        ).all()
        for evidence in evidence_rows:
            session.add(
                DefinitionEvidence(
                    definition_id=consolidated.id,
                    source_video_id=evidence.source_video_id,
                    segment_index=evidence.segment_index,
                    start_ms=evidence.start_ms,
                    end_ms=evidence.end_ms,
                    speaker_id=evidence.speaker_id,
                    quote=evidence.quote,
                    evidence_kind=evidence.evidence_kind,
                    dimensions=evidence.dimensions,
                    chart_event_ids=evidence.chart_event_ids,
                )
            )
        example_rows = session.scalars(
            select(DefinitionExample).where(DefinitionExample.definition_id == source_candidate.id)
        ).all()
        for example in example_rows:
            session.add(
                DefinitionExample(
                    definition_id=consolidated.id,
                    source_video_id=example.source_video_id,
                    start_ms=example.start_ms,
                    end_ms=example.end_ms,
                    label=example.label,
                    quote=example.quote,
                    observed_conditions=example.observed_conditions,
                    review_status="needs_review",
                )
            )
    session.commit()
    session.refresh(consolidated)
    return {
        **_candidate_dict(consolidated),
        "source_video_ids": video_ids,
        "cross_video_conflicts": conflicts,
        "idempotent_reuse": False,
    }


def _require_candidate(session: Session, definition_id: int) -> DefinitionCandidate:
    candidate = session.get(DefinitionCandidate, definition_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Definition candidate not found.")
    return candidate


def _candidate_dict(item: DefinitionCandidate) -> dict:
    return {
        "id": item.id,
        "concept_key": item.concept_key,
        "version_number": item.version_number,
        "source_video_id": item.source_video_id,
        "source_video_ids": (item.conditions or {}).get("source_video_ids", [item.source_video_id]),
        "source_speaker_id": item.source_speaker_id,
        "status": item.status,
        "summary": item.summary,
        "conditions": item.conditions,
        "exceptions": item.exceptions,
        "dimensions": item.dimensions,
        "evidence_count": item.evidence_count,
        "confidence": item.confidence,
        "confidence_semantics": "heuristic evidence coverage; not a calibrated probability",
        "definition_hash": item.definition_hash,
        "created_at": item.created_at.isoformat() if item.created_at else None,
        "updated_at": item.updated_at.isoformat() if item.updated_at else None,
    }


def _evidence_dict(item: DefinitionEvidence) -> dict:
    return {
        "id": item.id,
        "source_video_id": item.source_video_id,
        "segment_index": item.segment_index,
        "start_ms": item.start_ms,
        "end_ms": item.end_ms,
        "speaker_id": item.speaker_id,
        "quote": item.quote,
        "evidence_kind": item.evidence_kind,
        "dimensions": item.dimensions,
        "chart_event_ids": item.chart_event_ids,
    }


def _example_dict(item: DefinitionExample) -> dict:
    return {
        "id": item.id,
        "source_video_id": item.source_video_id,
        "start_ms": item.start_ms,
        "end_ms": item.end_ms,
        "label": item.label,
        "quote": item.quote,
        "observed_conditions": item.observed_conditions,
        "review_status": item.review_status,
    }


def _validation_dict(item: DefinitionValidationRun) -> dict:
    return {
        "id": item.id,
        "definition_id": item.definition_id,
        "dataset_id": item.dataset_id,
        "dataset_sha256": item.dataset_sha256,
        "timeframe": item.timeframe,
        "sample_count": item.sample_count,
        "positive_count": item.positive_count,
        "negative_count": item.negative_count,
        "metrics": item.metrics,
        "status": item.status,
        "created_at": item.created_at.isoformat() if item.created_at else None,
    }
