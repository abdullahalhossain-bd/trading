import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api.market_structure_routes import (
    MarketStructureRequest,
    analyze_market_structure_endpoint,
)
from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models import DefinitionCandidate
from trading_intelligence.database.models.video import Video, VideoSource


def _approved_candidate_session(status="approved"):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = Session(engine)
    source = VideoSource(
        source_type="upload",
        source_uri="upload://approved-bos-definition",
        title="Approved BOS definition",
        metadata_json={},
    )
    session.add(source)
    session.flush()
    video = Video(
        source_id=source.id, title="Approved BOS definition", status="stored", metadata_json={}
    )
    session.add(video)
    session.flush()
    candidate = DefinitionCandidate(
        concept_key="bos",
        version_number=1,
        source_video_id=video.id,
        status=status,
        summary="Approved candle-close rule",
        conditions={},
        exceptions=[],
        dimensions={
            "swing_reference": "previous swing high",
            "break_direction": "upward",
            "break_basis": "candle_close",
            "timeframe": ["H1"],
            "trend_context": ["mixed_or_insufficient"],
            "exceptions": [],
        },
        evidence_count=2,
        definition_hash="a" * 64,
        confidence=0.5,
    )
    session.add(candidate)
    session.commit()
    return engine, session, candidate.id


def _request(definition_id, *, apply=False, timeframe="H1"):
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 8, "high": 10, "low": 6, "close": 8},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 10, "high": 12, "low": 7, "close": 11},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 8, "high": 11, "low": 5, "close": 8},
        {"timestamp": "2026-01-01T00:03:00Z", "open": 8, "high": 14, "low": 3, "close": 8},
    ]
    return MarketStructureRequest(
        timeframe=timeframe,
        candles=candles,
        left_bars=1,
        right_bars=1,
        definition_id=definition_id,
        apply_approved_definition=apply,
    )


def test_approved_definition_runs_in_shadow_mode_without_changing_default_detector():
    engine, session, definition_id = _approved_candidate_session()
    try:
        result = analyze_market_structure_endpoint(_request(definition_id), session)
        assert result["definition_application"]["status"] == "shadow_only"
        assert result["definition_shadow_comparison"]["baseline_break_count"] == 0
        assert result["definition_shadow_comparison"]["candidate_break_count"] == 0
        assert result["structure_breaks"] == []
    finally:
        session.close()
        engine.dispose()


def test_approved_wick_definition_is_rejected_by_market_structure_detector():
    engine, session, definition_id = _approved_candidate_session()
    try:
        candidate = session.get(DefinitionCandidate, definition_id)
        candidate.dimensions = {
            **candidate.dimensions,
            "break_basis": "wick",
        }
        session.commit()
        with pytest.raises(HTTPException) as error:
            analyze_market_structure_endpoint(_request(definition_id), session)
        assert error.value.status_code == 409
        assert "wick-based definitions are not executable" in str(error.value.detail)
    finally:
        session.close()
        engine.dispose()


def test_approved_definition_can_be_applied_only_when_explicitly_requested():
    engine, session, definition_id = _approved_candidate_session()
    try:
        result = analyze_market_structure_endpoint(_request(definition_id, apply=True), session)
        assert result["definition_application"]["status"] == "applied"
        assert result["structure_breaks"] == []
    finally:
        session.close()
        engine.dispose()


def test_detector_rejects_definition_exceptions_it_cannot_enforce():
    engine, session, definition_id = _approved_candidate_session()
    try:
        candidate = session.get(DefinitionCandidate, definition_id)
        candidate.exceptions = ["A wick-only sweep without a confirmed swing is not BOS."]
        session.commit()
        with pytest.raises(HTTPException) as error:
            analyze_market_structure_endpoint(_request(definition_id, apply=True), session)
        assert error.value.status_code == 409
        assert "cannot safely enforce" in str(error.value.detail)
    finally:
        session.close()
        engine.dispose()


def test_detector_enforces_learned_range_exclusion():
    engine, session, definition_id = _approved_candidate_session()
    try:
        candidate = session.get(DefinitionCandidate, definition_id)
        candidate.exceptions = ["BOS is not valid in a ranging market."]
        session.commit()
        with pytest.raises(HTTPException) as error:
            analyze_market_structure_endpoint(_request(definition_id, apply=True), session)
        assert error.value.status_code == 409
        assert "excludes ranging" in str(error.value.detail)
    finally:
        session.close()
        engine.dispose()


def test_unapproved_definition_cannot_be_used_by_market_structure_detector():
    engine, session, definition_id = _approved_candidate_session(status="research_candidate")
    try:
        with pytest.raises(HTTPException) as error:
            analyze_market_structure_endpoint(_request(definition_id), session)
        assert error.value.status_code == 409
    finally:
        session.close()
        engine.dispose()


def test_approved_definition_requires_matching_timeframe():
    engine, session, definition_id = _approved_candidate_session()
    try:
        with pytest.raises(HTTPException) as error:
            analyze_market_structure_endpoint(_request(definition_id, timeframe="M5"), session)
        assert error.value.status_code == 409
    finally:
        session.close()
        engine.dispose()
