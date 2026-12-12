# Video-derived market-structure definitions and identification

## Purpose

The platform must infer the trader's terminology and demonstrate how a concept is identified from the supplied video. It must not require the user to provide a separate glossary. This is an evidence-first research feature, not an execution signal generator.

## Evidence hierarchy

1. Decode video frames and preserve source PTS, frame index, and source-file hash.
2. Detect chart region, candle bodies/wicks, axes, symbol/timeframe labels, and visible annotations. Keep OCR text and visual detections as separate evidence.
3. Extract the speaker's explanation with ASR, retaining word/segment timestamps, language, confidence, and original transcript.
4. Align speech phrases with chart frames by source timestamps. A speaker saying I-BOS is a terminology mention, not proof that the chart contains I-BOS.
5. Fetch independent OHLC candles only when market-time mapping is trustworthy. Use fully closed candles only for causal structure analysis.
6. Generate candidate definitions and identification rules from repeated explanation examples; compare them against chart evidence and OHLC events.
7. Record every candidate with source video hash, frame/segment references, rule version, confidence, uncertainty, and review state.

## Concepts and operational candidates

These are initial machine-readable research definitions. Trading communities and educators use some terms differently. I-BOS is not a universal standard; its rule must be learned from the speaker's repeated usage and remain speaker-specific until independently validated.

| Concept | Candidate identification evidence |
|---|---|
| Swing high / low | Local high/low relative to configurable bars on both sides. Mark the pivot only after right-side bars close; preserve confirmation time. |
| BOS | A candle close beyond a previously confirmed structural swing in the direction of the established trend. A wick-only breach is not BOS under this close-based rule. |
| CHoCH | A confirmed close-based break against the previously established structural direction. If trend state is unknown, report an unclassified structure break, not CHoCH. |
| I-BOS | Internal-structure BOS on a smaller swing scale nested inside external structure. Detect with separate internal/external pivot parameters; do not label every small break I-BOS. Require speaker-specific confirmation of wick/close and trend-context rules. |
| MSS | Candidate sequence: opposing-side liquidity sweep, directional displacement, then structure break/CHoCH within a bounded bar window. Report component evidence and sequence; never equate one break alone with MSS. |
| Liquidity pool | Repeated/equal confirmed swing highs (buy-side) or lows (sell-side) within an instrument-scaled tolerance. |
| Liquidity sweep | Price trades beyond a confirmed pool and closes back through the level. A wick beyond without a rejection close is only a liquidity breach candidate. |
| FVG | Three-candle imbalance: bullish when candle 3 low is above candle 1 high; bearish when candle 3 high is below candle 1 low. Track first touch and mitigation separately. |
| Order block | Candidate last opposing candle before a qualifying structural break. Track origin candle, bounds, mitigation, and invalidation. Do not claim institutional order flow from OHLC alone. |
| Displacement | Directional candle with range relative to prior-only ATR, sufficient body/range ratio, and close near the directional extreme. Thresholds must be configurable and evaluated per symbol/timeframe. |
| Inducement | Candidate sequence linking a liquidity sweep to later displacement and structure break within a configured window. The label remains interpretive, not directly observable. |
| Premium / discount | Position relative to 50% equilibrium of an explicitly identified dealing range. Do not invent range anchors from arbitrary lookback highs/lows. |
| Fibonacci OTE | Requires explicit swing anchors and configured ratios; anchors must be visually corroborated or supplied by a validated rule. |

## How the engine learns a speaker's definition

- Collect repeated timestamped teaching/explanation passages from the video corpus.
- Extract term mentions, definitions, contrastive statements, and step-by-step identification instructions. Preserve exact transcript spans.
- Link each explanation to the chart interval being discussed, but do not assume the visible chart proves the spoken claim.
- Build a candidate rule with required conditions, exclusions, timeframe/scale, confirmation policy, invalidation policy, and examples.
- Require multiple independent examples and counterexamples before promoting a candidate rule from provisional to reviewable.
- Detect contradictions between the speaker's own examples. Keep versioned definitions by speaker/course/source rather than merging conflicting meanings.
- Evaluate on held-out videos and manually adjudicated chart intervals. Measure precision, recall, false-positive rate, temporal localization error, and calibration. No concept is considered validated from synthetic unit tests alone.

## Output contract

Every detected event must contain:
- concept, definition_version, rule_id, status (candidate, confirmed_by_rule, ambiguous, or rejected), and interpretation_status.
- source_video_sha256, frame_indices, frame_timestamps_ms, and transcript segment references when available.
- OHLC candle indices/timestamps and exact pivot, level, close, wick, ATR, and sequence facts used by the rule.
- confidence, uncertainty_reasons, counter_evidence, and review_status.

A model-generated explanation cannot overwrite raw OCR, ASR, frame, or OHLC evidence. Ambiguous market-time alignment, duplicate/overlapping candles, missing chart calibration, or unconfirmed pivots must fail closed.

## Existing implementation to build on

The repository already has causal OHLC candidates for BOS/CHoCH, liquidity pools and sweeps, FVG, order blocks, displacement, and inducement sequences in src/trading_intelligence/market_structure.py. The video frame review layer exposes internal/external structure candidates and MSS candidates in src/trading_intelligence/video/market_structure_context.py.

These are heuristic candidates, not validated universal ICT definitions. Current I-BOS handling is a scale-based approximation (internal BOS separated from external BOS), not a learned speaker-specific definition. The next implementation must connect timestamped ASR teaching segments and chart annotations to these candidate rules, then build a versioned concept registry and evaluation dataset.

## Acceptance criteria

- No future-candle leakage; pivots are only available after confirmation.
- No event is called confirmed when market-time alignment is ambiguous/provisional.
- Every event is traceable to video hash, frames, transcript spans, and OHLC facts.
- Speaker-specific definitions retain provenance and conflicting variants.
- Held-out real videos include positive and hard-negative examples.
- Report per-concept precision/recall, false positives, calibration, and timestamp error.
- Human corrections enqueue idempotent re-analysis against immutable source hashes.
- No automatic trade execution or profitability claim.