import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api import definition_routes
from trading_intelligence.api.definition_routes import (
    DefinitionApprovalInput,
    DefinitionValidationInput,
    ValidationExampleInput,
    approve_definition_candidate,
    validate_definition_candidate,
)
from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models import DefinitionCandidate
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.learning.definition_learning import learn_definitions_from_analysis


def _candidate_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = Session(engine)
    source = VideoSource(
        source_type="upload",
        source_uri="upload://definition-api",
        title="Definition API",
        metadata_json={},
    )
    session.add(source)
    session.flush()
    video = Video(source_id=source.id, title="Definition API", status="stored", metadata_json={})
    session.add(video)
    session.commit()
    result = learn_definitions_from_analysis(
        session,
        video_id=video.id,
        analysis_document={
            "segments": [
                {
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "BOS happens when a candle closes above the previous swing high on H1 in bullish trend.",
                },
            ]
        },
    )
    session.commit()
    return engine, session, result["candidates"][0]["definition_id"]


def test_definition_cannot_be_approved_without_passing_validation(monkeypatch):
    engine, session, definition_id = _candidate_session()
    try:
        monkeypatch.setattr(definition_routes, "require_zone_reviewer", lambda _token: "reviewer")
        with pytest.raises(HTTPException) as error:
            approve_definition_candidate(
                definition_id,
                DefinitionApprovalInput(notes="reviewed"),
                session,
                "review-token",
            )
        assert error.value.status_code == 409
    finally:
        session.close()
        engine.dispose()


def test_wick_based_bos_definition_cannot_be_approved(monkeypatch):
    engine, session, definition_id = _candidate_session()
    try:
        monkeypatch.setattr(definition_routes, "require_zone_reviewer", lambda _token: "reviewer")
        examples = [
            ValidationExampleInput(
                detected=True,
                ground_truth=True,
                sample_id=f"p{i}",
                timeframe="H1",
                trend_context="bullish",
            )
            for i in range(15)
        ] + [
            ValidationExampleInput(
                detected=False,
                ground_truth=False,
                sample_id=f"n{i}",
                timeframe="H1",
                trend_context="bullish",
            )
            for i in range(15)
        ]
        validate_definition_candidate(
            definition_id,
            DefinitionValidationInput(
                dataset_id="held-out-bos-v1", timeframe="H1", examples=examples
            ),
            session,
        )
        candidate = session.get(DefinitionCandidate, definition_id)
        candidate.dimensions = {**candidate.dimensions, "break_basis": "wick"}
        session.commit()
        with pytest.raises(HTTPException) as error:
            approve_definition_candidate(
                definition_id,
                DefinitionApprovalInput(notes="wick-only definition"),
                session,
                "review-token",
            )
        assert error.value.status_code == 409
        assert "candle-close" in str(error.value.detail)
    finally:
        session.close()
        engine.dispose()


def test_definition_with_unenforceable_exceptions_cannot_be_approved(monkeypatch):
    engine, session, definition_id = _candidate_session()
    try:
        monkeypatch.setattr(definition_routes, "require_zone_reviewer", lambda _token: "reviewer")
        examples = [
            ValidationExampleInput(
                detected=True,
                ground_truth=True,
                sample_id=f"p{i}",
                timeframe="H1",
                trend_context="bullish",
            )
            for i in range(15)
        ] + [
            ValidationExampleInput(
                detected=False,
                ground_truth=False,
                sample_id=f"n{i}",
                timeframe="H1",
                trend_context="bullish",
            )
            for i in range(15)
        ]
        validate_definition_candidate(
            definition_id,
            DefinitionValidationInput(
                dataset_id="held-out-bos-v1", timeframe="H1", examples=examples
            ),
            session,
        )
        candidate = session.get(DefinitionCandidate, definition_id)
        candidate.exceptions = ["A wick-only sweep without a confirmed swing is not BOS."]
        session.commit()
        with pytest.raises(HTTPException) as error:
            approve_definition_candidate(
                definition_id,
                DefinitionApprovalInput(notes="reviewed"),
                session,
                "review-token",
            )
        assert error.value.status_code == 409
        assert "exceptions" in str(error.value.detail)
    finally:
        session.close()
        engine.dispose()


def test_definition_approval_requires_authenticated_human_and_passed_validation(monkeypatch):
    engine, session, definition_id = _candidate_session()
    try:
        monkeypatch.setattr(definition_routes, "require_zone_reviewer", lambda _token: "reviewer")
        examples = [
            ValidationExampleInput(
                detected=True,
                ground_truth=True,
                sample_id=f"p{i}",
                timeframe="H1",
                trend_context="bullish",
            )
            for i in range(15)
        ] + [
            ValidationExampleInput(
                detected=False,
                ground_truth=False,
                sample_id=f"n{i}",
                timeframe="H1",
                trend_context="bullish",
            )
            for i in range(15)
        ]
        validation = validate_definition_candidate(
            definition_id,
            DefinitionValidationInput(
                dataset_id="held-out-bos-v1", timeframe="H1", examples=examples
            ),
            session,
        )
        assert validation["status"] == "passed"
        assert len(validation["dataset_sha256"]) == 64
        approval = approve_definition_candidate(
            definition_id,
            DefinitionApprovalInput(notes="held-out validation reviewed"),
            session,
            "review-token",
        )
        candidate = session.get(DefinitionCandidate, definition_id)
        assert approval["status"] == "approved"
        assert candidate.status == "approved"
    finally:
        session.close()
        engine.dispose()
