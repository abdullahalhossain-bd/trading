# Speaker Identity Learning

## Goal

Build a persistent, evidence-backed profile describing who is speaking in a trading
video and how that speaker teaches. The profile is an attribution boundary for later
Concept Extraction and Knowledge Consolidation; it is not a personality classifier.

## Identity policy

- Diarization labels (for example, \`SPEAKER_00\`) are scoped to one recording only.
- Never merge two videos because their voice sounds similar. This implementation
  does not create voiceprints or perform speaker recognition from biometric audio.
- Cross-video linking is allowed only for a verified creator identifier or an
  explicit human-confirmed speaker ID.
- A public creator URL without verification produces a provisional identity only.
- Self-identification in a transcript is retained as a source claim, not treated as
  verified identity without corroboration.
- Unknown speakers remain unknown. Do not guess a person's real name.

## Profile contents

A versioned profile stores identity status and basis, optional display name,
languages, source video IDs, identity evidence, and timestamped teaching-style
observations. Teaching traits are limited to observable instructional patterns:
step-by-step, chart demonstration, example/counterexample driven, rule-first,
question-led, risk-focused, and repetition for emphasis.

Do not infer personality, intelligence, trustworthiness, profitability, or trading
skill from voice, accent, appearance, or presentation style.

## Evidence contract

Every identity claim should point to source video and, where applicable, transcript
timestamps and an exact quote. Every teaching observation requires a source video,
start/end timestamps, a controlled trait label, and review status. Model-generated
observations remain candidates until human review. Preserve original ASR and diarization
artifacts; this module validates and structures evidence rather than rewriting it.

## Multi-video update

Profiles are versioned. Existing evidence and source video references are preserved.
A profile merge with a different speaker ID is rejected. Provisional identities cannot
be used for automatic cross-video linking. Conflicts or uncertain attribution should
create separate profiles and await review rather than silently merging.

## Pipeline, database, and API integration

The automatic video pipeline now runs a `speaker_attribution` stage immediately
after transcription. It creates a recording-local unknown profile when no diarization
artifact exists. If an upstream diarization provider writes
`processed/video_{id}/audio/speaker_diarization.json`, the stage validates and persists
its `turns`, optional `creator_uri`, `identity_evidence`, `languages`,
`display_name`, and `teaching_observations`. The artifact is treated as untrusted
input and all turn/evidence fields are validated. A malformed artifact fails this
stage rather than silently inventing speakers.

SQLAlchemy tables and Alembic revisions `0006_speaker_identity` and
`0007_speaker_profile_versions` persist current profiles, immutable profile-version
snapshots, timestamped turns, and identity evidence. Apply migrations with
`alembic upgrade head`.

API endpoints:

- `GET /api/v1/speakers` — list persisted profiles.
- `GET /api/v1/speakers/{speaker_id}` — retrieve the current profile.
- `GET /api/v1/speakers/{speaker_id}/versions` — retrieve immutable profile snapshots.
- `GET /api/v1/videos/{video_id}/speakers` — retrieve video profiles and turns.
- `POST /api/v1/videos/{video_id}/speakers` — persist externally generated
  diarization turns, timestamped identity evidence, languages, and teaching
  observations. This endpoint does not run a diarization model.

Example request:

```json
{
  "turns": [
    {
      "speaker_label": "SPEAKER_00",
      "start_ms": 1200,
      "end_ms": 4300,
      "text": "First identify the external swing.",
      "language": "en",
      "confidence": 0.91
    }
  ],
  "creator_uri": "https://www.youtube.com/@example",
  "languages": ["en"],
  "identity_evidence": [
    {
      "evidence_type": "self_identification",
      "value": "Example Trader",
      "start_ms": 1200,
      "end_ms": 2100,
      "quote": "I am Example Trader."
    }
  ],
  "teaching_observations": [
    {
      "trait": "step_by_step",
      "status": "candidate",
      "source_video_id": "1",
      "start_ms": 1200,
      "end_ms": 4300
    }
  ]
}
```

A creator URL remains provisional and video-scoped. Cross-video linking through
the API requires an explicit `human_confirmed_speaker_id` plus a valid configured
`X-Reviewer-Token`; voice similarity is never used. The public API does not accept a
caller-supplied verified creator ID. Actual
speaker diarization inference remains an external integration; the ASR engine does
not currently assign speaker labels. No end-to-end identity accuracy claim is made.

## Acceptance tests

- Recording-local diarization labels never link different videos.
- Verified creator IDs resolve deterministically across videos.
- Unverified creator URLs remain provisional.
- Self-identification requires a timestamped source claim.
- Teaching-style traits require timestamped source evidence and controlled labels.
- Profile versions preserve evidence and reject cross-speaker merges.
- No voice biometric profile is generated.
