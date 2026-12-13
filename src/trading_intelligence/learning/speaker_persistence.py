"""Transactional persistence helpers for evidence-backed speaker profiles."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from trading_intelligence.database.models.speaker import (
    SpeakerIdentityEvidence,
    SpeakerProfile,
    SpeakerProfileVersion,
    SpeakerTurn,
)
from trading_intelligence.learning.speaker_identity import (
    SpeakerIdentityError,
    build_speaker_profile,
    resolve_speaker_identity,
    validate_identity_evidence,
    validate_speaker_turns,
)


def persist_video_speakers(
    session: Session,
    *,
    video_id: int,
    diarization_turns: list[dict],
    creator_uri: str | None = None,
    verified_creator_id: str | None = None,
    human_confirmed_speaker_id: str | None = None,
    identity_evidence: list[dict] | None = None,
    teaching_observations: list[dict] | None = None,
    languages: list[str] | None = None,
    display_name: str | None = None,
) -> dict:
    """Persist recording-local diarization; identity merges require explicit verification."""
    validated_turns = validate_speaker_turns(diarization_turns, video_id=str(video_id))
    labels = sorted({turn["speaker_label"] for turn in validated_turns})
    if not labels:
        labels = ["unknown"]
    if human_confirmed_speaker_id is not None and not validated_turns:
        raise SpeakerIdentityError(
            "A speaker can only be human-confirmed when timestamped diarization turns are supplied."
        )
    if human_confirmed_speaker_id is not None and len(labels) > 1:
        raise SpeakerIdentityError(
            "Confirm one diarization speaker per request; separate labels must not be merged."
        )
    normalized_identity_evidence = [
        {**item, "source_video_id": str(video_id)}
        for item in (identity_evidence or [])
        if isinstance(item, dict)
    ]
    normalized_teaching_observations = [
        {**item, "source_video_id": str(video_id)}
        for item in (teaching_observations or [])
        if isinstance(item, dict)
    ]
    stored_turn_count = 0
    speaker_ids = []
    speaker_id_by_label = {}
    for label in labels:
        identity = resolve_speaker_identity(
            video_id=str(video_id),
            creator_uri=creator_uri,
            verified_creator_id=verified_creator_id,
            human_confirmed_speaker_id=human_confirmed_speaker_id,
            diarization_label=label,
        )
        speaker_id = identity["speaker_id"]
        speaker_id_by_label[label] = speaker_id
        prior = session.get(SpeakerProfile, speaker_id)
        prior_profile = None
        if prior is not None:
            prior_profile = {
                "speaker_id": prior.speaker_id,
                "identity_status": prior.identity_status,
                "cross_video_link_allowed": prior.cross_video_link_allowed,
                "identity_evidence": prior.identity_evidence or [],
                "source_video_ids": prior.source_video_ids or [],
                "languages": prior.languages or [],
                "teaching_observations": prior.teaching_observations or [],
                "profile_version": prior.profile_version,
                "display_name": prior.display_name,
            }
        # Do not allow an unverified identity to attach to a profile already used elsewhere.
        profile = build_speaker_profile(
            identity=identity,
            video_id=str(video_id),
            display_name=display_name,
            languages=languages,
            identity_evidence=normalized_identity_evidence,
            teaching_observations=normalized_teaching_observations,
            previous_profile=prior_profile,
        )
        if prior is None:
            prior = SpeakerProfile(speaker_id=speaker_id)
            session.add(prior)
        for field in (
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
        ):
            setattr(prior, field, profile[field])
        if identity.get("creator_uri"):
            prior.creator_uri = identity["creator_uri"]
        session.flush()
        session.add(
            SpeakerProfileVersion(
                speaker_id=speaker_id,
                version_number=profile["profile_version"],
                profile_json=profile,
            )
        )
        speaker_ids.append(speaker_id)

        for item in validate_identity_evidence(normalized_identity_evidence):
            exists = session.scalar(
                select(SpeakerIdentityEvidence.id).where(
                    SpeakerIdentityEvidence.speaker_id == speaker_id,
                    SpeakerIdentityEvidence.source_video_id == video_id,
                    SpeakerIdentityEvidence.evidence_type == item["evidence_type"],
                    SpeakerIdentityEvidence.value == item["value"],
                    SpeakerIdentityEvidence.start_ms == item["start_ms"],
                )
            )
            if exists is None:
                session.add(
                    SpeakerIdentityEvidence(
                        speaker_id=speaker_id,
                        source_video_id=video_id,
                        evidence_type=item["evidence_type"],
                        value=item["value"],
                        start_ms=item["start_ms"],
                        end_ms=item["end_ms"],
                        quote=item["quote"],
                        verification_status=item["verification_status"],
                    )
                )
        for turn in validated_turns:
            if turn["speaker_label"] != label:
                continue
            existing = session.scalar(
                select(SpeakerTurn).where(
                    SpeakerTurn.video_id == video_id,
                    SpeakerTurn.turn_index == turn["turn_index"],
                )
            )
            if existing is None:
                session.add(
                    SpeakerTurn(
                        video_id=video_id,
                        speaker_id=speaker_id,
                        turn_index=turn["turn_index"],
                        speaker_label=label,
                        start_ms=turn["start_ms"],
                        end_ms=turn["end_ms"],
                        text=turn["text"],
                        language=turn["language"],
                        diarization_confidence=turn["diarization_confidence"],
                    )
                )
            elif (
                existing.speaker_id != speaker_id
                or existing.speaker_label != label
                or existing.start_ms != turn["start_ms"]
                or existing.end_ms != turn["end_ms"]
                or existing.text != turn["text"]
            ):
                raise SpeakerIdentityError(
                    "A persisted diarization turn is immutable; changed evidence needs a new turn index."
                )
            stored_turn_count += 1
    session.flush()
    return {
        "video_id": video_id,
        "speaker_ids": sorted(set(speaker_ids)),
        "speaker_id_by_label": speaker_id_by_label,
        "identity_status": "awaiting_diarization"
        if not validated_turns
        else "diarization_persisted",
        "turn_count": stored_turn_count,
        "cross_video_linking_policy": "verified_identity_only",
    }


def persist_trader_behavior_profile(
    session: Session,
    *,
    speaker_id: str,
    video_analyses: list[dict],
    min_rule_occurrences: int = 2,
) -> dict:
    """Incrementally persist a speaker's behavior profile from new video segments."""
    from trading_intelligence.learning.trader_behavior_profile import (
        TraderBehaviorProfile,
        aggregate_trader_behavior_profile,
    )

    speaker = session.get(SpeakerProfile, speaker_id)
    if speaker is None:
        raise SpeakerIdentityError(f"Unknown speaker_id: {speaker_id}")
    stored = dict(speaker.trader_behavior_profile or {})
    existing = TraderBehaviorProfile.from_dict(stored) if stored else None
    profile = aggregate_trader_behavior_profile(
        speaker_id,
        video_analyses,
        existing_profile=existing,
        min_rule_occurrences=min_rule_occurrences,
    )
    speaker.trader_behavior_profile = profile.to_dict()
    latest_version = session.scalar(
        select(func.max(SpeakerProfileVersion.version_number)).where(
            SpeakerProfileVersion.speaker_id == speaker_id
        )
    ) or 0
    speaker.profile_version = max(int(speaker.profile_version or 0), latest_version) + 1
    session.flush()
    session.add(
        SpeakerProfileVersion(
            speaker_id=speaker_id,
            version_number=speaker.profile_version,
            profile_json={
                **(stored or {}),
                "trader_behavior_profile": profile.to_dict(),
                "profile_version": speaker.profile_version,
            },
        )
    )
    session.flush()
    return profile.to_dict()
