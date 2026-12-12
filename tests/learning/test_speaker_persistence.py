from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api.speaker_routes import (
    VideoSpeakerIngest,
    get_speaker_profile,
    ingest_video_speakers,
    list_speaker_profile_versions,
    list_video_speakers,
)
from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.speaker import (
    SpeakerProfile,
    SpeakerProfileVersion,
    SpeakerTurn,
)
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.learning.speaker_identity import SpeakerIdentityError
from trading_intelligence.learning.speaker_persistence import persist_video_speakers


def _session():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    return engine


def _video(session, title):
    source = VideoSource(
        source_type="upload",
        source_uri=f"upload://{title}",
        title=title,
        metadata_json={},
    )
    session.add(source)
    session.flush()
    video = Video(
        source_id=source.id,
        title=title,
        status="stored",
        storage_uri=f"local-video://{title}.mp4",
        metadata_json={},
    )
    session.add(video)
    session.commit()
    return video


def test_pipeline_persists_unknown_recording_local_profile_without_fake_turns():
    engine = _session()
    try:
        with Session(engine) as session:
            video = _video(session, "unknown")
            result = persist_video_speakers(session, video_id=video.id, diarization_turns=[])
            session.commit()

            assert result["identity_status"] == "awaiting_diarization"
            profile = session.get(SpeakerProfile, result["speaker_ids"][0])
            assert profile.identity_status == "unknown"
            assert profile.cross_video_link_allowed is False
            assert profile.source_video_ids == [str(video.id)]
            assert session.scalars(select(SpeakerTurn)).all() == []
            api_result = list_video_speakers(video.id, session)
            assert api_result["status"] == "awaiting_diarization"
            assert len(api_result["profiles"]) == 1
    finally:
        engine.dispose()


def test_diarization_turns_and_identity_evidence_are_persisted_with_source_provenance():
    engine = _session()
    try:
        with Session(engine) as session:
            video = _video(session, "diarized")
            result = persist_video_speakers(
                session,
                video_id=video.id,
                diarization_turns=[
                    {
                        "speaker_label": "SPEAKER_00",
                        "start_ms": 100,
                        "end_ms": 900,
                        "text": "Look at the external swing.",
                        "language": "en",
                        "confidence": 0.9,
                    }
                ],
                creator_uri="https://www.youtube.com/@example",
                identity_evidence=[
                    {
                        "evidence_type": "self_identification",
                        "value": "Example Trader",
                        "start_ms": 100,
                        "end_ms": 300,
                        "quote": "I am Example Trader.",
                    }
                ],
                teaching_observations=[
                    {
                        "trait": "step_by_step",
                        "status": "candidate",
                        "source_video_id": "untrusted-other-video",
                        "start_ms": 100,
                        "end_ms": 900,
                    }
                ],
            )
            session.commit()

            profile = session.get(SpeakerProfile, result["speaker_ids"][0])
            assert profile.identity_status == "provisional"
            assert profile.cross_video_link_allowed is False
            assert profile.teaching_observations[0]["source_video_id"] == str(video.id)
            assert profile.identity_evidence[0]["source_video_id"] == str(video.id)
            turns = session.scalars(select(SpeakerTurn)).all()
            assert len(turns) == 1
            assert turns[0].start_ms == 100
            assert turns[0].end_ms == 900
            assert turns[0].speaker_id == profile.speaker_id
    finally:
        engine.dispose()


def test_same_diarization_label_in_different_videos_never_merges_profiles():
    engine = _session()
    try:
        with Session(engine) as session:
            first_video = _video(session, "first")
            second_video = _video(session, "second")
            first = persist_video_speakers(
                session,
                video_id=first_video.id,
                diarization_turns=[
                    {
                        "speaker_label": "SPEAKER_00",
                        "start_ms": 0,
                        "end_ms": 100,
                        "text": "First recording",
                    }
                ],
            )
            second = persist_video_speakers(
                session,
                video_id=second_video.id,
                diarization_turns=[
                    {
                        "speaker_label": "SPEAKER_00",
                        "start_ms": 0,
                        "end_ms": 100,
                        "text": "Second recording",
                    }
                ],
            )
            session.commit()
            assert first["speaker_ids"][0] != second["speaker_ids"][0]
            assert len(session.scalars(select(SpeakerProfile)).all()) == 2
    finally:
        engine.dispose()


def test_explicit_human_confirmation_links_same_speaker_across_videos():
    engine = _session()
    try:
        with Session(engine) as session:
            first_video = _video(session, "confirmed-first")
            second_video = _video(session, "confirmed-second")
            first = persist_video_speakers(
                session,
                video_id=first_video.id,
                human_confirmed_speaker_id="speaker-human-confirmed",
                diarization_turns=[
                    {
                        "speaker_label": "SPEAKER_00",
                        "start_ms": 0,
                        "end_ms": 100,
                        "text": "First",
                    }
                ],
            )
            second = persist_video_speakers(
                session,
                video_id=second_video.id,
                human_confirmed_speaker_id="speaker-human-confirmed",
                diarization_turns=[
                    {
                        "speaker_label": "SPEAKER_02",
                        "start_ms": 200,
                        "end_ms": 300,
                        "text": "Second",
                    }
                ],
            )
            session.commit()
            assert first["speaker_ids"] == second["speaker_ids"]
            profile = session.get(SpeakerProfile, "speaker-human-confirmed")
            assert profile.identity_status == "verified"
            assert profile.source_video_ids == [str(first_video.id), str(second_video.id)]
    finally:
        engine.dispose()


def test_api_ingests_diarization_and_returns_profile(monkeypatch):
    engine = _session()
    try:
        import trading_intelligence.api.speaker_routes as speaker_routes

        monkeypatch.setattr(speaker_routes, "require_zone_reviewer", lambda token: "reviewer")
        with Session(engine) as session:
            video = _video(session, "api")
            result = ingest_video_speakers(
                video.id,
                VideoSpeakerIngest(
                    turns=[
                        {
                            "speaker_label": "SPEAKER_00",
                            "start_ms": 10,
                            "end_ms": 20,
                            "text": "BOS",
                        }
                    ],
                    human_confirmed_speaker_id="speaker-api-confirmed",
                    display_name="Trader",
                    languages=["en", "bn"],
                ),
                session,
            )
            assert result["turn_count"] == 1
            profile = get_speaker_profile("speaker-api-confirmed", session)
            assert profile["display_name"] == "Trader"
            assert profile["languages"] == ["bn", "en"]
    finally:
        engine.dispose()


def test_confirmed_identity_cannot_merge_multiple_labels_in_one_request():
    engine = _session()
    try:
        with Session(engine) as session:
            video = _video(session, "multiple-labels")
            try:
                persist_video_speakers(
                    session,
                    video_id=video.id,
                    human_confirmed_speaker_id="one-human",
                    diarization_turns=[
                        {"speaker_label": "SPEAKER_00", "start_ms": 0, "end_ms": 10, "text": "A"},
                        {"speaker_label": "SPEAKER_01", "start_ms": 10, "end_ms": 20, "text": "B"},
                    ],
                )
            except SpeakerIdentityError:
                pass
            else:
                raise AssertionError("Different diarization labels must not be merged.")
    finally:
        engine.dispose()


def test_profile_versions_are_immutable_database_snapshots():
    engine = _session()
    try:
        with Session(engine) as session:
            video = _video(session, "version-history")
            identity = {
                "speaker_id": "speaker-versioned",
                "identity_status": "verified",
                "identity_basis": "explicit_human_confirmation",
                "cross_video_link_allowed": True,
            }
            from trading_intelligence.learning.speaker_identity import build_speaker_profile

            first = build_speaker_profile(
                identity=identity, video_id=str(video.id), languages=["en"]
            )
            profile = SpeakerProfile(
                speaker_id=first["speaker_id"],
                **{
                    key: first[key]
                    for key in (
                        "identity_status",
                        "identity_basis",
                        "cross_video_link_allowed",
                        "display_name",
                        "languages",
                        "source_video_ids",
                        "identity_evidence",
                        "teaching_observations",
                        "teaching_style",
                        "profile_version",
                        "profile_status",
                        "safety",
                    )
                },
            )
            session.add(profile)
            session.add(
                SpeakerProfileVersion(
                    speaker_id=profile.speaker_id,
                    version_number=first["profile_version"],
                    profile_json=first,
                )
            )
            second = build_speaker_profile(
                identity=identity,
                video_id=str(video.id),
                languages=["bn"],
                previous_profile=first,
            )
            profile.languages = second["languages"]
            profile.profile_version = second["profile_version"]
            session.add(
                SpeakerProfileVersion(
                    speaker_id=profile.speaker_id,
                    version_number=second["profile_version"],
                    profile_json=second,
                )
            )
            session.commit()

            versions = list_speaker_profile_versions(profile.speaker_id, session)
            assert [item["version_number"] for item in versions] == [1, 2]
            assert versions[0]["profile"]["languages"] == ["en"]
            assert versions[1]["profile"]["languages"] == ["bn", "en"]
            assert len(session.scalars(select(SpeakerProfileVersion)).all()) == 2
    finally:
        engine.dispose()
