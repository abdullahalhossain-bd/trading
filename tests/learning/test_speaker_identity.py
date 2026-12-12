import pytest

from trading_intelligence.learning.speaker_identity import (
    SpeakerIdentityError,
    build_speaker_profile,
    build_teaching_style_profile,
    normalize_creator_uri,
    resolve_speaker_identity,
    validate_identity_evidence,
    validate_speaker_turns,
)


def test_diarization_labels_are_recording_local():
    first = resolve_speaker_identity(video_id="video-a", diarization_label="SPEAKER_00")
    second = resolve_speaker_identity(video_id="video-b", diarization_label="SPEAKER_00")
    assert first["speaker_id"] != second["speaker_id"]
    assert first["identity_status"] == "unknown"
    assert first["cross_video_link_allowed"] is False


def test_verified_creator_identity_is_stable_across_videos():
    first = resolve_speaker_identity(video_id="a", verified_creator_id="channel-123")
    second = resolve_speaker_identity(video_id="b", verified_creator_id="channel-123")
    assert first["speaker_id"] == second["speaker_id"]
    assert first["cross_video_link_allowed"] is True


def test_human_confirmation_takes_precedence():
    result = resolve_speaker_identity(
        video_id="video-a",
        diarization_label="SPEAKER_01",
        human_confirmed_speaker_id="speaker-confirmed",
    )
    assert result["speaker_id"] == "speaker-confirmed"


def test_creator_uri_is_normalized_but_provisional():
    result = resolve_speaker_identity(
        video_id="video-a", creator_uri="https://www.youtube.com/@Example/?feature=share"
    )
    assert result["creator_uri"] == "https://youtube.com/@Example"
    assert result["identity_status"] == "provisional"
    assert result["cross_video_link_allowed"] is False


@pytest.mark.parametrize(
    "uri",
    [
        "http://youtube.com/@trader",
        "https://user:pass@example.com/channel",
        "not-a-url",
    ],
)
def test_unsafe_creator_uri_is_rejected(uri):
    with pytest.raises(SpeakerIdentityError):
        normalize_creator_uri(uri)


def test_turn_validation_preserves_timestamps_and_rejects_invalid_turns():
    turns = validate_speaker_turns(
        [
            {"speaker_label": "SPEAKER_00", "start_ms": 100, "end_ms": 500, "text": "BOS"},
            {"speaker_label": "SPEAKER_00", "start_ms": 500, "end_ms": 500, "text": "invalid"},
            {"speaker_label": "SPEAKER_01", "start_ms": 600, "end_ms": 800, "text": ""},
        ],
        video_id="video-a",
    )
    assert len(turns) == 1
    assert turns[0]["start_ms"] == 100
    assert turns[0]["identity_scope"] == "recording_local"


def test_identity_evidence_requires_source_and_timed_self_identification():
    evidence = validate_identity_evidence(
        [
            {
                "evidence_type": "self_identification",
                "value": "I am Alex",
                "source_video_id": "video-a",
                "start_ms": 1000,
                "end_ms": 2500,
                "quote": "I am Alex",
            },
            {
                "evidence_type": "self_identification",
                "value": "Maybe Alex",
                "source_video_id": "video-a",
            },
            {"evidence_type": "unknown_guess", "value": "Alex", "source_video_id": "video-a"},
        ]
    )
    assert len(evidence) == 1
    assert evidence[0]["verification_status"] == "source_claim_unverified"


def test_teaching_style_requires_allowed_trait_and_timestamped_evidence():
    result = build_teaching_style_profile(
        [
            {
                "trait": "chart_demonstration",
                "status": "human_verified",
                "source_video_id": "video-a",
                "start_ms": 100,
                "end_ms": 500,
            },
            {
                "trait": "chart_demonstration",
                "status": "candidate",
                "source_video_id": "video-b",
                "start_ms": 200,
                "end_ms": 600,
            },
            {
                "trait": "confident_personality",
                "status": "human_verified",
                "source_video_id": "video-a",
                "start_ms": 100,
                "end_ms": 500,
            },
        ]
    )
    assert result["traits"][0]["observation_count"] == 2
    assert result["traits"][0]["status"] == "candidate"
    assert "confident_personality" not in str(result)


def test_profile_versions_preserve_evidence_and_reject_other_speaker():
    identity = resolve_speaker_identity(video_id="video-a", verified_creator_id="channel-1")
    first = build_speaker_profile(
        identity=identity,
        video_id="video-a",
        languages=["en"],
        identity_evidence=[
            {
                "evidence_type": "verified_channel_metadata",
                "value": "Channel One",
                "source_video_id": "video-a",
            }
        ],
    )
    second = build_speaker_profile(
        identity=identity,
        video_id="video-b",
        languages=["bn", "EN"],
        previous_profile=first,
    )
    assert second["profile_version"] == 2
    assert second["source_video_ids"] == ["video-a", "video-b"]
    assert second["languages"] == ["bn", "en"]
    assert len(second["identity_evidence"]) == 1
    other = resolve_speaker_identity(video_id="video-c", verified_creator_id="channel-2")
    with pytest.raises(SpeakerIdentityError):
        build_speaker_profile(identity=other, video_id="video-c", previous_profile=second)


def test_unverified_identity_cannot_claim_cross_video_link_permission():
    identity = {
        "speaker_id": "speaker-unsafe",
        "identity_status": "provisional",
        "cross_video_link_allowed": True,
    }
    with pytest.raises(SpeakerIdentityError):
        build_speaker_profile(identity=identity, video_id="video-a")


def test_unverified_creator_uri_is_scoped_to_one_video():
    first = resolve_speaker_identity(video_id="video-a", creator_uri="https://youtube.com/@trader")
    second = resolve_speaker_identity(video_id="video-b", creator_uri="https://youtube.com/@trader")
    assert first["speaker_id"] != second["speaker_id"]


def test_provisional_profile_cannot_be_updated_from_another_video():
    first_identity = resolve_speaker_identity(
        video_id="video-a", creator_uri="https://youtube.com/@trader"
    )
    second_identity = resolve_speaker_identity(
        video_id="video-b", creator_uri="https://youtube.com/@trader"
    )
    first = build_speaker_profile(identity=first_identity, video_id="video-a")
    with pytest.raises(SpeakerIdentityError):
        build_speaker_profile(identity=second_identity, video_id="video-b", previous_profile=first)


def test_provisional_creator_uri_does_not_merge_two_speakers_in_one_video():
    first = resolve_speaker_identity(
        video_id="video-a",
        creator_uri="https://youtube.com/@trader",
        diarization_label="SPEAKER_00",
    )
    second = resolve_speaker_identity(
        video_id="video-a",
        creator_uri="https://youtube.com/@trader",
        diarization_label="SPEAKER_01",
    )
    assert first["speaker_id"] != second["speaker_id"]


def test_provisional_profile_can_accumulate_evidence_from_same_recording():
    identity = resolve_speaker_identity(
        video_id="video-a",
        creator_uri="https://youtube.com/@trader",
        diarization_label="SPEAKER_00",
    )
    first = build_speaker_profile(identity=identity, video_id="video-a")
    second = build_speaker_profile(
        identity=identity,
        video_id="video-a",
        languages=["en"],
        previous_profile=first,
    )
    assert second["profile_version"] == 2
    assert second["source_video_ids"] == ["video-a"]
