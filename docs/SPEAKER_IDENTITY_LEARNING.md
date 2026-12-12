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

## Current implementation boundary

This increment provides deterministic identity resolution, turn validation,
identity-evidence validation, teaching-style aggregation, and profile versioning.
It is not yet wired into the video pipeline, database persistence, or a speaker
diarization model. Those integrations require a migration/API decision and annotated
multi-speaker video fixtures. No end-to-end identity accuracy claim is made.

## Acceptance tests

- Recording-local diarization labels never link different videos.
- Verified creator IDs resolve deterministically across videos.
- Unverified creator URLs remain provisional.
- Self-identification requires a timestamped source claim.
- Teaching-style traits require timestamped source evidence and controlled labels.
- Profile versions preserve evidence and reject cross-speaker merges.
- No voice biometric profile is generated.
