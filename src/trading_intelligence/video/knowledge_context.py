"""Project-owned SMC/ICT terminology and evidence guidance for video analysis.

Definitions are operational working notes, not universal trading standards. Strategy
rules configured by a trader take precedence over generic terminology.
"""

from __future__ import annotations

import re
from typing import Any

SCHEMA_VERSION = "trading_knowledge_library_v1"

CONCEPTS: dict[str, dict[str, Any]] = {
    "BOS": {
        "name": "Break of Structure",
        "aliases": (r"(?<![A-Za-z0-9_-])BOS\b", r"break of structure"),
        "definition": (
            "A confirmed break of a previously confirmed swing level in the direction "
            "of the current structure bias."
        ),
        "required_evidence": [
            "confirmed swing pivot",
            "later candle close beyond that pivot",
            "pivot confirmation occurred before the break",
        ],
        "false_positive_checks": [
            "wick-only penetration",
            "pivot not yet confirmed",
            "same-candle dual-side break",
        ],
        "engine": "trading_intelligence.market_structure._detect_structure_breaks",
    },
    "I_BOS": {
        "name": "Internal Break of Structure",
        "aliases": (r"\bi[- ]?BOS\b", r"\binternal BOS\b"),
        "definition": (
            "A break of a confirmed internal swing level using a smaller swing scale "
            "than the external structure."
        ),
        "required_evidence": [
            "internal swing definition and parameters",
            "confirmed internal pivot",
            "later close beyond internal pivot",
        ],
        "false_positive_checks": [
            "do not confuse internal break with external BOS",
            "do not infer internal structure from a single wick",
        ],
        "engine": "video.market_structure_context.internal_structure.internal_BOS_candidates",
    },
    "CHoCH": {
        "name": "Change of Character",
        "aliases": (r"\bCHoCH\b", r"change of character"),
        "definition": (
            "A confirmed close-based structure break against the previously established "
            "structure direction."
        ),
        "required_evidence": [
            "prior directional structure",
            "confirmed opposing swing pivot",
            "close beyond opposing pivot",
        ],
        "false_positive_checks": [
            "no established prior bias",
            "wick-only break",
            "unconfirmed pivot",
        ],
        "engine": "trading_intelligence.market_structure._detect_structure_breaks",
    },
    "MSS": {
        "name": "Market Structure Shift",
        "aliases": (r"\bMSS\b", r"market structure shift"),
        "definition": (
            "A trader-defined structural shift; this project treats sweep, directional "
            "displacement and a subsequent confirmed opposing structure break as a "
            "stronger MSS candidate sequence."
        ),
        "required_evidence": [
            "prior structure context",
            "optional liquidity sweep",
            "directional displacement",
            "subsequent confirmed structure break",
        ],
        "false_positive_checks": [
            "do not label every CHoCH as MSS",
            "do not use future candles before their close",
            "do not infer intent from OHLC alone",
        ],
        "engine": "inducement sequence in trading_intelligence.market_structure",
    },
    "LIQUIDITY_SWEEP": {
        "name": "Liquidity Sweep",
        "aliases": (r"\bliquidity sweep\b", r"\bsweep(?:ed|ing)?\b", r"\bstop hunt\b"),
        "definition": (
            "Price trades beyond a previously confirmed liquidity pool and closes back "
            "across the pool level."
        ),
        "required_evidence": [
            "confirmed pool from at least two same-side pivots",
            "wick beyond pool plus configured buffer",
            "close back across pool",
        ],
        "false_positive_checks": [
            "single unconfirmed high/low",
            "close remains beyond pool",
            "pool not confirmed before sweep",
        ],
        "engine": "trading_intelligence.market_structure._detect_liquidity_pools_and_sweeps",
    },
    "FVG": {
        "name": "Fair Value Gap",
        "aliases": (r"\bFVG\b", r"fair value gap", r"imbalance"),
        "definition": (
            "A three-candle price gap where the first and third candle ranges do not "
            "overlap in the directional pattern."
        ),
        "required_evidence": [
            "three ordered candles",
            "directional gap bounds",
            "middle-candle direction consistent with the candidate",
        ],
        "false_positive_checks": [
            "gap below configured minimum size",
            "incorrect candle ordering",
            "later mitigation must not be projected backward",
        ],
        "engine": "trading_intelligence.market_structure._detect_fair_value_gaps",
    },
    "ORDER_BLOCK": {
        "name": "Order Block",
        "aliases": (r"\border block\b", r"\bOB\b"),
        "definition": (
            "A candidate last opposing candle before a confirmed structure break; the "
            "project records its full candle range and later mitigation/invalidation."
        ),
        "required_evidence": [
            "confirmed structure break",
            "last opposing candle before break",
            "origin candle range",
        ],
        "false_positive_checks": [
            "do not label every opposite candle an order block",
            "track mitigation and invalidation separately",
        ],
        "engine": "trading_intelligence.market_structure._detect_order_blocks",
    },
    "DISPLACEMENT": {
        "name": "Displacement",
        "aliases": (r"\bdisplacement\b", r"\bimpulse move\b"),
        "definition": (
            "A directional candle with a large range relative to prior-only ATR, a "
            "substantial body and a close near its directional extreme."
        ),
        "required_evidence": [
            "prior-only ATR baseline",
            "range/ATR threshold",
            "body ratio threshold",
            "close-location threshold",
        ],
        "false_positive_checks": [
            "do not use the current candle in its own ATR baseline",
            "large wick with small body",
            "weak close location",
        ],
        "engine": "trading_intelligence.market_structure._detect_displacement_candles",
    },
    "INDUCEMENT": {
        "name": "Inducement Sequence",
        "aliases": (r"\binducement\b", r"\bIDM\b"),
        "definition": (
            "A candidate sequence linking an opposing-side liquidity sweep to "
            "same-direction displacement and a later structure break."
        ),
        "required_evidence": [
            "liquidity sweep",
            "directional displacement after sweep",
            "later structure break within configured bar limit",
        ],
        "false_positive_checks": [
            "wrong sweep side for direction",
            "events out of order",
            "missing displacement or structure break",
        ],
        "engine": "trading_intelligence.market_structure._detect_inducement_sequences",
    },
    "PREMIUM_DISCOUNT": {
        "name": "Premium / Discount",
        "aliases": (r"\bpremium\b", r"\bdiscount\b", r"\bequilibrium\b"),
        "definition": (
            "Price location relative to the 50% midpoint of an explicitly selected dealing range."
        ),
        "required_evidence": [
            "identified dealing-range high",
            "identified dealing-range low",
            "calculated 50% equilibrium",
        ],
        "false_positive_checks": [
            "range anchors are ambiguous",
            "do not use arbitrary chart extremes",
            "premium/discount is range-relative, not an absolute price",
        ],
        "engine": "range-anchor calculation (requires explicit range selection)",
    },
    "FIBONACCI": {
        "name": "Fibonacci Retracement",
        "aliases": (r"\bfibonacci\b", r"\bfib(?:onacci)?\s*(?:level|retracement)?\b", r"\bOTE\b"),
        "definition": (
            "A retracement level calculated from two explicitly identified swing "
            "anchors and a stated ratio."
        ),
        "required_evidence": [
            "visible or explicitly supplied anchor A",
            "visible or explicitly supplied anchor B",
            "ratio and direction convention",
        ],
        "false_positive_checks": [
            "do not infer anchors from a ratio label alone",
            "do not assume OTE convention without strategy configuration",
        ],
        "engine": "calibrated price-axis plus explicit swing anchors (requires chart evidence)",
    },
}

_COMPILED = {
    key: tuple(re.compile(alias, re.IGNORECASE) for alias in item["aliases"])
    for key, item in CONCEPTS.items()
}


def match_knowledge_concepts(text: str) -> list[dict[str, Any]]:
    """Return exact concept mentions with project-owned definitions and evidence rules."""
    if not isinstance(text, str) or not text.strip():
        return []
    matches: list[dict[str, Any]] = []
    for concept_id, patterns in _COMPILED.items():
        spans = [
            {"start_char": match.start(), "end_char": match.end(), "matched_text": match.group(0)}
            for pattern in patterns
            for match in pattern.finditer(text)
        ]
        if not spans:
            continue
        concept = CONCEPTS[concept_id]
        matches.append(
            {
                "concept_id": concept_id,
                "name": concept["name"],
                "definition": concept["definition"],
                "mentions": sorted(spans, key=lambda item: item["start_char"]),
                "required_evidence": list(concept["required_evidence"]),
                "false_positive_checks": list(concept["false_positive_checks"]),
                "engine_reference": concept["engine"],
                "status": "knowledge_reference_only",
            }
        )
    return matches


def build_knowledge_context(
    speech_segments: list[dict[str, Any]],
    visual_records: list[dict[str, Any]],
    *,
    alignment_window_ms: int = 5000,
) -> dict[str, Any]:
    """Link transcript concept mentions to nearby frame/OCR observations without asserting truth."""
    if type(alignment_window_ms) is not int or not 0 <= alignment_window_ms <= 60_000:
        raise ValueError("alignment_window_ms must be an integer between 0 and 60000.")
    if not isinstance(speech_segments, list) or not isinstance(visual_records, list):
        raise ValueError("speech_segments and visual_records must be lists.")

    results: list[dict[str, Any]] = []
    for segment_index, segment in enumerate(speech_segments):
        if not isinstance(segment, dict):
            continue
        text = segment.get("text") or segment.get("original_text") or ""
        start_ms = segment.get("start_ms")
        end_ms = segment.get("end_ms")
        if not isinstance(text, str) or type(start_ms) is not int or type(end_ms) is not int:
            continue
        if start_ms < 0 or end_ms < start_ms:
            continue
        concepts = match_knowledge_concepts(text)
        if not concepts:
            continue
        nearby: list[dict[str, Any]] = []
        for record in visual_records:
            if not isinstance(record, dict) or type(record.get("timestamp_ms")) is not int:
                continue
            record_time = record["timestamp_ms"]
            distance = (
                0
                if start_ms <= record_time <= end_ms
                else min(abs(record_time - start_ms), abs(record_time - end_ms))
            )
            if distance > alignment_window_ms:
                continue
            evidence = record.get("evidence")
            if not isinstance(evidence, dict):
                evidence = {}
            nearby.append(
                {
                    "modality": record.get("modality"),
                    "source_id": record.get("source_id"),
                    "timestamp_ms": record_time,
                    "distance_ms": distance,
                    "evidence_status": record.get("evidence_status", "unverified_observation"),
                    "evidence_summary": {
                        key: evidence[key]
                        for key in ("frame", "zone", "price_axis_calibration", "fields")
                        if key in evidence
                    },
                }
            )
        nearby.sort(key=lambda item: (item["distance_ms"], item["timestamp_ms"]))
        results.append(
            {
                "segment_index": segment.get("segment_index", segment_index),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "original_transcript": text,
                "recognition_quality": segment.get("recognition_quality", "unscored"),
                "concepts": concepts,
                "nearby_visual_evidence": nearby,
                "corroboration_status": (
                    "temporally_near_unverified_visual_evidence"
                    if nearby
                    else "no_nearby_visual_evidence"
                ),
                "interpretation_status": "research_only_unverified",
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "source": "project_owned_trading_knowledge",
        "alignment_window_ms": alignment_window_ms,
        "concept_mention_count": sum(len(item["concepts"]) for item in results),
        "segments": results,
        "limitations": [
            "A transcript mention does not prove that the chart contains the named concept.",
            "Temporal proximity is not semantic confirmation; visual evidence remains unverified.",
            "Concept definitions are operational project notes; trader-specific rules may differ.",
            "No price, trade direction, entry, stop or target is inferred from a term mention.",
        ],
    }
