from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models import (
    DefinitionCandidate,
    DefinitionEvidence,
    DefinitionExample,
)
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.learning.definition_learning import learn_definitions_from_analysis


def _new_video(session):
    source = VideoSource(
        source_type="upload",
        source_uri="upload://definition-learning",
        title="Definition learning fixture",
        metadata_json={},
    )
    session.add(source)
    session.flush()
    video = Video(
        source_id=source.id,
        title="Definition learning fixture",
        status="stored",
        metadata_json={},
    )
    session.add(video)
    session.commit()
    return video


def test_definition_candidates_persist_evidence_examples_and_versions_idempotently():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    try:
        with Session(engine) as session:
            video = _new_video(session)
            first_document = {
                "segments": [
                    {
                        "start_ms": 1000,
                        "end_ms": 2400,
                        "text": "Bullish BOS happens when a candle closes above the previous swing high on H1.",
                    },
                    {
                        "start_ms": 3000,
                        "end_ms": 4600,
                        "text": "A wick above the swing high is not BOS unless the candle closes above it.",
                    },
                ]
            }
            first = learn_definitions_from_analysis(
                session, video_id=video.id, analysis_document=first_document
            )
            session.commit()

            assert first["candidate_count"] == 1
            candidate_id = first["candidates"][0]["definition_id"]
            candidate = session.get(DefinitionCandidate, candidate_id)
            assert candidate.status == "research_candidate"
            assert candidate.version_number == 1
            evidence = session.scalars(
                select(DefinitionEvidence).where(DefinitionEvidence.definition_id == candidate_id)
            ).all()
            examples = session.scalars(
                select(DefinitionExample).where(DefinitionExample.definition_id == candidate_id)
            ).all()
            assert len(evidence) == 2
            assert {item.label for item in examples} == {"positive", "negative"}
            assert all(item.review_status == "needs_review" for item in examples)

            repeated = learn_definitions_from_analysis(
                session, video_id=video.id, analysis_document=first_document
            )
            session.commit()
            assert repeated["candidates"][0]["definition_id"] == candidate_id
            assert (
                session.scalars(
                    select(DefinitionEvidence).where(
                        DefinitionEvidence.definition_id == candidate_id
                    )
                )
                .all()
                .__len__()
                == 2
            )

            changed_document = {
                "segments": first_document["segments"]
                + [
                    {
                        "start_ms": 5000,
                        "end_ms": 6200,
                        "text": "On M15, BOS requires a candle close above the previous swing high in bullish trend.",
                    }
                ]
            }
            changed = learn_definitions_from_analysis(
                session, video_id=video.id, analysis_document=changed_document
            )
            session.commit()
            assert changed["candidates"][0]["version_number"] == 2
            versions = session.scalars(
                select(DefinitionCandidate)
                .where(
                    DefinitionCandidate.concept_key == "bos",
                    DefinitionCandidate.source_video_id == video.id,
                )
                .order_by(DefinitionCandidate.version_number)
            ).all()
            assert [item.version_number for item in versions] == [1, 2]
    finally:
        engine.dispose()
