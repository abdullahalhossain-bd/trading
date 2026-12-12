import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api.definition_routes import (
    DefinitionConsolidationInput,
    consolidate_verified_speaker_definitions,
)
from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models import (
    DefinitionCandidate,
    DefinitionEvidence,
    DefinitionExample,
    SpeakerProfile,
)
from trading_intelligence.database.models.video import Video, VideoSource


def _consolidation_fixture(identity_status="verified", cross_video_link_allowed=True):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = Session(engine)
    video_ids = []
    for index in range(2):
        source = VideoSource(
            source_type="upload",
            source_uri=f"upload://consolidation-{index}",
            title=f"Consolidation {index}",
            metadata_json={},
        )
        session.add(source)
        session.flush()
        video = Video(
            source_id=source.id,
            title=f"Consolidation {index}",
            status="stored",
            metadata_json={},
        )
        session.add(video)
        session.flush()
        video_ids.append(video.id)
    speaker_id = "verified-speaker-001"
    session.add(
        SpeakerProfile(
            speaker_id=speaker_id,
            identity_status=identity_status,
            identity_basis="human_confirmation",
            cross_video_link_allowed=cross_video_link_allowed,
            display_name="Verified Trader",
            languages=["en"],
            source_video_ids=[str(item) for item in video_ids],
            identity_evidence=[],
            teaching_observations=[],
            teaching_style={},
            safety={"unverified_identity_auto_merge": False},
        )
    )
    for index, video_id in enumerate(video_ids):
        dimensions = {
            "swing_reference": "previous swing high",
            "break_direction": "upward",
            "break_basis": "candle_close",
            "timeframe": ["H1"] if index == 0 else ["M15"],
            "trend_context": ["bullish"],
        }
        candidate = DefinitionCandidate(
            concept_key="bos",
            version_number=1,
            source_video_id=video_id,
            source_speaker_id=speaker_id,
            status="research_candidate",
            summary="Source-video BOS candidate",
            conditions=dimensions,
            exceptions=[],
            dimensions=dimensions,
            evidence_count=1,
            definition_hash=str(index + 1) * 64,
            confidence=0.4 + index * 0.1,
        )
        session.add(candidate)
        session.flush()
        session.add(
            DefinitionEvidence(
                definition_id=candidate.id,
                source_video_id=video_id,
                segment_index=0,
                start_ms=1000,
                end_ms=2000,
                speaker_id=speaker_id,
                quote=f"Video {index}: BOS requires candle close above swing high.",
                evidence_kind="definition",
                dimensions=dimensions,
                chart_event_ids=[],
            )
        )
        session.add(
            DefinitionExample(
                definition_id=candidate.id,
                source_video_id=video_id,
                start_ms=1000,
                end_ms=2000,
                label="positive",
                quote=f"Video {index}: BOS example.",
                observed_conditions=dimensions,
                review_status="needs_review",
            )
        )
    session.commit()
    return engine, session, video_ids


def test_verified_speaker_definition_consolidation_preserves_source_evidence_and_conflicts():
    engine, session, video_ids = _consolidation_fixture()
    try:
        result = consolidate_verified_speaker_definitions(
            DefinitionConsolidationInput(concept_key="bos", video_ids=video_ids),
            session,
        )
        candidate_id = result["id"]
        assert result["status"] == "research_candidate"
        assert result["source_video_ids"] == video_ids
        assert "timeframe" in result["cross_video_conflicts"]
        assert result["dimensions"]["timeframe"] == [["H1"], ["M15"]]
        evidence = session.scalars(
            select(DefinitionEvidence).where(DefinitionEvidence.definition_id == candidate_id)
        ).all()
        examples = session.scalars(
            select(DefinitionExample).where(DefinitionExample.definition_id == candidate_id)
        ).all()
        assert {item.source_video_id for item in evidence} == set(video_ids)
        assert len(examples) == 2

        repeated = consolidate_verified_speaker_definitions(
            DefinitionConsolidationInput(concept_key="bos", video_ids=video_ids),
            session,
        )
        assert repeated["id"] == candidate_id
        assert repeated["idempotent_reuse"] is True
    finally:
        session.close()
        engine.dispose()


def test_unverified_speaker_cannot_consolidate_definitions_across_videos():
    engine, session, video_ids = _consolidation_fixture(
        identity_status="provisional",
        cross_video_link_allowed=False,
    )
    try:
        with pytest.raises(HTTPException) as error:
            consolidate_verified_speaker_definitions(
                DefinitionConsolidationInput(concept_key="bos", video_ids=video_ids),
                session,
            )
        assert error.value.status_code == 409
    finally:
        session.close()
        engine.dispose()
