"""Evidence-first speaker identity and teaching-profile primitives.

Diarization labels are recording-local. Cross-video linking requires a verified
creator identifier or an explicit human confirmation; voice biometrics are not used.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Any
from urllib.parse import urlsplit, urlunsplit

PROFILE_SCHEMA_VERSION = "speaker_profile_v1"
IDENTITY_STATUSES = {"verified", "provisional", "unknown"}
EVIDENCE_STATUSES = {"candidate", "human_verified", "source_verified"}
TEACHING_TRAITS = {
    "step_by_step",
    "chart_demonstration",
    "example_driven",
    "counterexample_driven",
    "rule_first",
    "question_led",
    "risk_focused",
    "repetition_for_emphasis",
}


class SpeakerIdentityError(ValueError):
    """Raised when speaker identity evidence is malformed or unsafe to apply."""


def _non_empty_string(value: Any, field: str, *, max_length: int = 512) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > max_length:
        raise SpeakerIdentityError(
            f"{field} must be a non-empty string of at most {max_length} chars."
        )
    return value.strip()


def normalize_creator_uri(value: str) -> str:
    """Normalize a public HTTPS creator URL, dropping query and fragment data."""
    raw = _non_empty_string(value, "creator_uri", max_length=2048)
    parsed = urlsplit(raw)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise SpeakerIdentityError("creator_uri must be an HTTPS URL.")
    if parsed.username or parsed.password or parsed.port not in (None, 443):
        raise SpeakerIdentityError("creator_uri must not contain credentials or a custom port.")
    host = parsed.hostname.lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    path = re.sub(r"/+", "/", parsed.path or "/").rstrip("/") or "/"
    return urlunsplit(("https", host, path, "", ""))


def _stable_id(namespace: str, identity_key: str) -> str:
    digest = hashlib.sha256(f"{namespace}:{identity_key}".encode()).hexdigest()[:24]
    return f"{namespace}_{digest}"


def resolve_speaker_identity(
    *,
    video_id: str,
    creator_uri: str | None = None,
    verified_creator_id: str | None = None,
    human_confirmed_speaker_id: str | None = None,
    diarization_label: str | None = None,
) -> dict[str, Any]:
    """Resolve identity conservatively; diarization labels never prove cross-video identity."""
    video_key = _non_empty_string(video_id, "video_id", max_length=256)
    if human_confirmed_speaker_id is not None:
        speaker_id = _non_empty_string(human_confirmed_speaker_id, "human_confirmed_speaker_id")
        return {
            "speaker_id": speaker_id,
            "identity_status": "verified",
            "identity_basis": "explicit_human_confirmation",
            "cross_video_link_allowed": True,
        }
    if verified_creator_id is not None:
        creator_id = _non_empty_string(verified_creator_id, "verified_creator_id")
        return {
            "speaker_id": _stable_id("speaker", f"creator:{creator_id}"),
            "identity_status": "verified",
            "identity_basis": "verified_creator_id",
            "cross_video_link_allowed": True,
        }
    label = (
        _non_empty_string(diarization_label, "diarization_label")
        if diarization_label
        else "unknown"
    )
    if creator_uri is not None:
        normalized_uri = normalize_creator_uri(creator_uri)
        return {
            "speaker_id": _stable_id(
                "speaker_provisional",
                f"video:{video_key}:speaker:{label}:creator_uri:{normalized_uri}",
            ),
            "identity_status": "provisional",
            "identity_basis": "creator_uri_unverified",
            "creator_uri": normalized_uri,
            "cross_video_link_allowed": False,
        }
    local_key = f"video:{video_key}:speaker:{label}"
    return {
        "speaker_id": _stable_id("speaker_local", local_key),
        "identity_status": "unknown",
        "identity_basis": "recording_local_diarization_only",
        "cross_video_link_allowed": False,
    }


def _bounded_confidence(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if numeric != numeric or numeric in (float("inf"), float("-inf")) or not 0 <= numeric <= 1:
        return None
    return round(numeric, 4)


def validate_speaker_turns(turns: list[dict[str, Any]], *, video_id: str) -> list[dict[str, Any]]:
    """Validate diarization turns while preserving source timestamps."""
    source_id = _non_empty_string(video_id, "video_id", max_length=256)
    validated = []
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        label, start_ms, end_ms, text = (
            turn.get("speaker_label"),
            turn.get("start_ms"),
            turn.get("end_ms"),
            turn.get("text"),
        )
        if (
            not isinstance(label, str)
            or not label.strip()
            or type(start_ms) is not int
            or type(end_ms) is not int
            or start_ms < 0
            or end_ms <= start_ms
            or not isinstance(text, str)
            or not text.strip()
        ):
            continue
        validated.append(
            {
                "video_id": source_id,
                "turn_index": index,
                "speaker_label": label.strip()[:128],
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": text.strip()[:4000],
                "language": turn.get("language") if isinstance(turn.get("language"), str) else None,
                "diarization_confidence": _bounded_confidence(turn.get("confidence")),
                "identity_scope": "recording_local",
            }
        )
    return validated


def validate_identity_evidence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Retain source-grounded identity claims; never infer a person's real name."""
    accepted = []
    allowed = {"self_identification", "verified_channel_metadata", "human_confirmation"}
    for item in evidence:
        if not isinstance(item, dict):
            continue
        kind, value, source_id = (
            item.get("evidence_type"),
            item.get("value"),
            item.get("source_video_id"),
        )
        if kind not in allowed or not all(
            isinstance(field, str) and field.strip() for field in (value, source_id)
        ):
            continue
        start_ms, end_ms = item.get("start_ms"), item.get("end_ms")
        if kind == "self_identification" and (
            type(start_ms) is not int
            or type(end_ms) is not int
            or start_ms < 0
            or end_ms <= start_ms
        ):
            continue
        accepted.append(
            {
                "evidence_type": kind,
                "value": value.strip()[:512],
                "source_video_id": source_id.strip()[:256],
                "start_ms": start_ms if type(start_ms) is int and start_ms >= 0 else None,
                "end_ms": end_ms if type(end_ms) is int and end_ms > 0 else None,
                "quote": item.get("quote", "")[:1000] if isinstance(item.get("quote"), str) else "",
                "verification_status": (
                    "verified"
                    if kind in {"verified_channel_metadata", "human_confirmation"}
                    else "source_claim_unverified"
                ),
            }
        )
    return accepted


def build_teaching_style_profile(observations: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate labelled instructional observations, not personality traits."""
    counts: Counter[str] = Counter()
    evidence_refs: dict[str, list[dict[str, Any]]] = {}
    for item in observations:
        if not isinstance(item, dict):
            continue
        trait, status = item.get("trait"), item.get("status")
        video_id, start_ms, end_ms = (
            item.get("source_video_id"),
            item.get("start_ms"),
            item.get("end_ms"),
        )
        if (
            trait not in TEACHING_TRAITS
            or status not in EVIDENCE_STATUSES
            or not isinstance(video_id, str)
            or not video_id.strip()
            or type(start_ms) is not int
            or type(end_ms) is not int
            or start_ms < 0
            or end_ms <= start_ms
        ):
            continue
        counts[trait] += 1
        evidence_refs.setdefault(trait, []).append(
            {
                "source_video_id": video_id,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "status": status,
            }
        )
    return {
        "traits": [
            {
                "trait": trait,
                "observation_count": count,
                "status": "human_reviewed"
                if all(ref["status"] == "human_verified" for ref in evidence_refs[trait])
                else "candidate",
                "evidence": evidence_refs[trait],
            }
            for trait, count in sorted(counts.items())
        ],
        "interpretation_status": "evidence_backed_observations_not_personality_inference",
    }


def build_speaker_profile(
    *,
    identity: dict[str, Any],
    video_id: str,
    display_name: str | None = None,
    languages: list[str] | None = None,
    identity_evidence: list[dict[str, Any]] | None = None,
    teaching_observations: list[dict[str, Any]] | None = None,
    previous_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a versioned profile, preserving evidence and rejecting cross-speaker merges."""
    if not isinstance(identity, dict) or identity.get("identity_status") not in IDENTITY_STATUSES:
        raise SpeakerIdentityError("identity must contain a supported identity_status.")
    speaker_id = _non_empty_string(identity.get("speaker_id"), "speaker_id", max_length=256)
    source_video_id = _non_empty_string(video_id, "video_id", max_length=256)
    if identity.get("identity_status") != "verified" and identity.get("cross_video_link_allowed"):
        raise SpeakerIdentityError("Only verified identities may allow cross-video linking.")
    prior = previous_profile if isinstance(previous_profile, dict) else {}
    if prior and prior.get("speaker_id") != speaker_id:
        raise SpeakerIdentityError("Cannot merge profiles with different speaker IDs.")
    prior_video_ids = (
        prior.get("source_video_ids") if isinstance(prior.get("source_video_ids"), list) else []
    )
    same_recording_update = source_video_id in prior_video_ids
    if (
        prior
        and not same_recording_update
        and (
            identity["identity_status"] != "verified"
            or prior.get("identity_status") != "verified"
            or identity.get("cross_video_link_allowed") is not True
            or prior.get("cross_video_link_allowed") is not True
        )
    ):
        raise SpeakerIdentityError(
            "Cross-video profile updates require verified identity on both versions."
        )
    old_evidence = (
        prior.get("identity_evidence") if isinstance(prior.get("identity_evidence"), list) else []
    )
    new_evidence = validate_identity_evidence(identity_evidence or [])
    evidence_by_key = {
        json.dumps(item, sort_keys=True, ensure_ascii=False): item
        for item in [*old_evidence, *new_evidence]
        if isinstance(item, dict)
    }
    version = prior.get("profile_version", 0)
    if type(version) is not int or version < 0:
        version = 0
    old_videos = (
        prior.get("source_video_ids") if isinstance(prior.get("source_video_ids"), list) else []
    )
    source_videos = sorted({str(item) for item in [*old_videos, source_video_id] if item})
    old_languages = prior.get("languages") if isinstance(prior.get("languages"), list) else []
    language_values = [*old_languages, *(languages or [])]
    normalized_languages = sorted(
        {
            value.strip().lower()
            for value in language_values
            if isinstance(value, str) and value.strip() and len(value.strip()) <= 32
        }
    )
    old_observations = (
        prior.get("teaching_observations")
        if isinstance(prior.get("teaching_observations"), list)
        else []
    )
    style_inputs = [*old_observations, *(teaching_observations or [])]
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "speaker_id": speaker_id,
        "identity_status": identity["identity_status"],
        "identity_basis": identity.get("identity_basis", "unknown"),
        "cross_video_link_allowed": identity.get("cross_video_link_allowed") is True,
        "display_name": (
            display_name.strip()[:256]
            if isinstance(display_name, str) and display_name.strip()
            else prior.get("display_name")
        ),
        "languages": normalized_languages,
        "source_video_ids": source_videos,
        "identity_evidence": [evidence_by_key[key] for key in sorted(evidence_by_key)],
        "teaching_observations": style_inputs,
        "teaching_style": build_teaching_style_profile(style_inputs),
        "profile_version": version + 1,
        "profile_status": "needs_review" if identity["identity_status"] != "verified" else "active",
        "safety": {
            "voice_biometrics_used": False,
            "diarization_is_recording_local": True,
            "unverified_identity_auto_merge": False,
            "model_extracted_teaching_traits_require_review": True,
        },
    }
