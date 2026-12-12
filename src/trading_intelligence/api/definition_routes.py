from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from trading_intelligence.api.routes import require_zone_reviewer
from trading_intelligence.database.models import (
    DefinitionApproval,
    DefinitionCandidate,
    DefinitionExample,
    DefinitionValidationRun,
)
from trading_intelligence.database.session import get_db
from trading_intelligence.learning.definition_learning import (
    CONCEPT_DIMENSIONS,
    calculate_validation_metrics,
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
def get_definition_candidate(
    definition_id: int, session: Session = Depends(get_db)
) -> dict:
    candidate = session.get(DefinitionCandidate, definition_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Definition candidate not found.")
    result = _candidate_dict(candidate)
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


@router.get("/definitions/{definition_id}/examples")
def list_definition_examples(
    definition_id: int, session: Session = Depends(get_db)
) -> list[dict]:
    _require_candidate(session, definition_id)
    examples = session.scalars(
        select(DefinitionExample)
        .where(DefinitionExample.definition_id == definition_id)
        .order_by(DefinitionExample.start_ms, DefinitionExample.id)
    ).all()
    return [_example_dict(item) for item in examples]


@router.get("/definitions/{definition_id}/versions")
def list_definition_versions(
    definition_id: int, session: Session = Depends(get_db)
) -> list[dict]:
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
        raise HTTPException(status_code=409, detail="Approved or deprecated definitions are immutable.")
    metrics = calculate_validation_metrics(
        [item.model_dump() for item in payload.examples]
    )
    run = DefinitionValidationRun(
        definition_id=definition_id,
        dataset_id=payload.dataset_id,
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
    strata_contextual = bool(stratified) and not any(
        "unspecified" in key for key in stratified
    )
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
            "swing_reference", "break_direction", "break_basis", "timeframe", "trend_context"
        }
        missing_dimensions = [
            key for key in sorted(required_dimensions) if not candidate.dimensions.get(key)
        ]
        if missing_dimensions:
            raise HTTPException(
                status_code=409,
                detail="BOS definition is missing required dimensions: " + ", ".join(missing_dimensions),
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
    session.add(DefinitionApproval(
        definition_id=definition_id,
        reviewer=reviewer_identity,
        decision="deprecated",
        notes=payload.notes,
    ))
    session.commit()
    return {"definition_id": definition_id, "status": candidate.status}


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
        "timeframe": item.timeframe,
        "sample_count": item.sample_count,
        "positive_count": item.positive_count,
        "negative_count": item.negative_count,
        "metrics": item.metrics,
        "status": item.status,
        "created_at": item.created_at.isoformat() if item.created_at else None,
    }
