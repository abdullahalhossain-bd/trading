"""Evidence-first extraction and validation primitives for trading concept definitions."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from trading_intelligence.database.models import (
    DefinitionCandidate,
    DefinitionEvidence,
    DefinitionExample,
    SpeakerTurn,
    VideoEvent,
)

CONCEPT_ALIASES: dict[str, tuple[str, ...]] = {
    "bos": (r"\bbos\b", r"break of structure"),
    "choch": (r"\bchoch\b", r"change of character"),
    "mss": (r"\bmss\b", r"market structure shift"),
    "fvg": (r"\bfvg\b", r"fair value gap"),
    "order_block": (r"\border blocks?\b", r"\bob\b"),
    "liquidity_sweep": (r"liquidity sweep", r"\bsweep(?:ed|ing)?\b", r"stop hunt"),
}
CONCEPT_DIMENSIONS: dict[str, tuple[str, ...]] = {
    key: (
        "swing_reference",
        "break_direction",
        "break_basis",
        "timeframe",
        "trend_context",
        "candle_confirmation",
        "exceptions",
        "multi_timeframe_context",
    )
    for key in CONCEPT_ALIASES
}
_RULE_CUES = re.compile(
    r"\b(if|when|only|unless|requires?|must|need(?:s)?|close[sd]?|closing|wick|"
    r"swing|pivot|higher high|lower low|break(?:s|ing)? above|break(?:s|ing)? below|"
    r"bullish|bearish|uptrend|downtrend|range|timeframe|candle body|displacement)\b",
    re.IGNORECASE,
)
_NEGATIVE = re.compile(
    r"\b(not|no|never|does not|doesn't|is not|isn't|without|except|unless|invalid)\b",
    re.IGNORECASE,
)
_POSITIVE = re.compile(
    r"\b(counts as|is a|becomes|confirms|valid when|forms when|breaks above|breaks below)\b",
    re.IGNORECASE,
)
_TIMEFRAME = re.compile(r"\b(?:M1|M5|M15|M30|H1|H4|D1|W1|MN1)\b", re.IGNORECASE)


def _segment_text(segment: dict[str, Any]) -> str:
    value = segment.get("text") or segment.get("original_text") or ""
    return value.strip() if isinstance(value, str) else ""


def classify_bos_exception(text: str) -> str | None:
    """Return a detector-enforceable exception kind, or None when semantics are unknown."""
    lower = text.casefold()
    excludes_range = bool(
        re.search(r"\b(?:range|ranging)\b", lower)
        and re.search(
            r"\b(?:not valid|invalid|no bos|not bos|does not count|doesn't count)\b",
            lower,
        )
    )
    return "exclude_range" if excludes_range else None


def _extract_dimensions(text: str) -> tuple[dict[str, Any], list[str]]:
    lower = text.casefold()
    dimensions: dict[str, Any] = {}
    has_close = bool(re.search(r"\b(close|closes|closing|candle close|body close)\b", lower))
    has_wick = bool(re.search(r"\bwick\b", lower))
    wick_requires_close = bool(
        re.search(
            r"\bwick\b.{0,120}\b(?:is not|isn't|does not|doesn't|not)\b"
            r".{0,80}\b(?:bos|break|structure)\b.{0,100}\b(?:unless|until)\b"
            r".{0,80}\bclose",
            lower,
        )
    )
    close_not_required = bool(
        re.search(
            r"\bclose\b.{0,60}\b(?:is not|required|necessary)|\bno candle close required\b", lower
        )
    )
    if has_close and has_wick:
        if wick_requires_close:
            dimensions["break_basis"] = "candle_close"
        elif close_not_required:
            dimensions["break_basis"] = "wick"
        else:
            dimensions["break_basis"] = "wick_and_close_discussed"
    elif has_close:
        dimensions["break_basis"] = "candle_close"
    elif has_wick:
        dimensions["break_basis"] = "wick"
    breaks_above = bool(re.search(r"\b(above|over|higher than|breaks above)\b", lower))
    breaks_below = bool(re.search(r"\b(below|under|lower than|breaks below)\b", lower))
    if breaks_above and breaks_below:
        dimensions["break_direction"] = "ambiguous"
    elif breaks_above:
        dimensions["break_direction"] = "upward"
    elif breaks_below:
        dimensions["break_direction"] = "downward"
    swing = re.search(
        r"\b(previous swing high|previous swing low|swing high|swing low|previous high|previous low|pivot high|pivot low)\b",
        lower,
    )
    if swing:
        dimensions["swing_reference"] = swing.group(1)
    timeframes = sorted({item.upper() for item in _TIMEFRAME.findall(text)})
    if timeframes:
        dimensions["timeframe"] = timeframes
    range_is_excluded = classify_bos_exception(text) == "exclude_range"
    trend_terms = [
        term
        for term in ("bullish", "bearish", "uptrend", "downtrend", "range", "ranging")
        if re.search(rf"\b{term}\b", lower)
        and not (range_is_excluded and term in {"range", "ranging"})
    ]
    if trend_terms:
        dimensions["trend_context"] = trend_terms
    if re.search(r"\b(body|displacement|impulse|strong candle)\b", lower):
        dimensions["candle_confirmation"] = "body_or_displacement_mentioned"
    is_exception = bool(
        re.search(
            r"\b(?:except|excluding|not when|does not count when|doesn't count when|"
            r"no bos when|not valid (?:in|during)|invalid (?:in|during)|avoid|ignore)\b",
            lower,
        )
    )
    exceptions = [text[:1000]] if is_exception else []
    dimensions["exceptions"] = exceptions
    if re.search(
        r"\b(higher|lower|multi|multiple)[ -]?timeframe\b|\bHTF\b|\bLTF\b", text, re.IGNORECASE
    ):
        dimensions["multi_timeframe_context"] = "explicitly_discussed"
    return dimensions, exceptions


def _classify_evidence(text: str, dimensions: dict[str, Any]) -> str:
    if _NEGATIVE.search(text):
        return "negative_example"
    if _POSITIVE.search(text) or (dimensions and _RULE_CUES.search(text)):
        return "definition"
    return "explanation"


def extract_definition_observations(
    segments: list[dict[str, Any]], *, video_id: int
) -> dict[str, Any]:
    """Extract rule-bearing observations; bare mentions never create definitions.

    Adjacent transcript segments are considered together to handle ASR sentence
    fragmentation. Evidence quotes remain exact source segment text joined in order.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ignored_mentions = 0
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            continue
        text = _segment_text(segment)
        if not text:
            continue
        for concept_key, aliases in CONCEPT_ALIASES.items():
            if not any(re.search(alias, text, re.IGNORECASE) for alias in aliases):
                continue
            if _RULE_CUES.search(text) or _NEGATIVE.search(text):
                context_items = [segment]
            else:
                context_items = []
                current_start = segment.get("start_ms")
                current_end = segment.get("end_ms")
                for context_index in range(max(0, index - 1), min(len(segments), index + 2)):
                    context_item = segments[context_index]
                    if not isinstance(context_item, dict) or not _segment_text(context_item):
                        continue
                    if context_index != index:
                        neighbor_start = context_item.get("start_ms")
                        neighbor_end = context_item.get("end_ms")
                        if all(
                            type(value) is int
                            for value in (current_start, current_end, neighbor_start, neighbor_end)
                        ):
                            gap_ms = (
                                max(0, current_start - neighbor_end)
                                if context_index < index
                                else max(0, neighbor_start - current_end)
                            )
                            if gap_ms > 2500:
                                continue
                    context_items.append(context_item)
            context_text = " ".join(_segment_text(item) for item in context_items)
            if not _RULE_CUES.search(context_text) and not _NEGATIVE.search(context_text):
                ignored_mentions += 1
                continue
            dimensions, exceptions = _extract_dimensions(context_text)
            label = _classify_evidence(context_text, dimensions)
            starts = [
                item.get("start_ms") for item in context_items if type(item.get("start_ms")) is int
            ]
            ends = [item.get("end_ms") for item in context_items if type(item.get("end_ms")) is int]
            grouped[concept_key].append(
                {
                    "segment_index": index,
                    "start_ms": min(starts) if starts else segment.get("start_ms"),
                    "end_ms": max(ends) if ends else segment.get("end_ms"),
                    "quote": context_text[:4000],
                    "label": label,
                    "dimensions": dimensions,
                    "exceptions": exceptions,
                }
            )
    return {
        "video_id": video_id,
        "concepts": dict(grouped),
        "ignored_bare_mentions": ignored_mentions,
        "status": "research_only_unverified",
        "source_transcript_modified": False,
    }


def _stable_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def learn_definitions_from_analysis(
    session: Session, *, video_id: int, analysis_document: dict[str, Any]
) -> dict[str, Any]:
    """Persist one immutable candidate version per concept and source video."""
    segments = analysis_document.get("segments", [])
    if segments is None:
        segments = []
    if not isinstance(segments, list):
        raise ValueError("Transcript analysis segments must be a list.")
    observations = extract_definition_observations(segments, video_id=video_id)
    created: list[dict[str, Any]] = []
    for concept_key, evidence_items in observations["concepts"].items():
        dimensions: dict[str, Any] = {}
        exceptions: list[str] = []
        for item in evidence_items:
            for key, value in item["dimensions"].items():
                if key not in dimensions:
                    dimensions[key] = value
                elif dimensions[key] != value:
                    existing = (
                        dimensions[key] if isinstance(dimensions[key], list) else [dimensions[key]]
                    )
                    incoming = value if isinstance(value, list) else [value]
                    dimensions[key] = sorted({str(part) for part in existing + incoming})
            exceptions.extend(item["exceptions"])
        definition_payload = {
            "concept_key": concept_key,
            "dimensions": dimensions,
            "exceptions": sorted(set(exceptions)),
            "evidence": [(item["segment_index"], item["quote"]) for item in evidence_items],
        }
        definition_hash = _stable_hash(definition_payload)
        source_speaker_ids: set[str] = set()
        matched_speaker_count = 0
        for evidence_item in evidence_items:
            start_value = evidence_item["start_ms"]
            end_value = evidence_item["end_ms"]
            if isinstance(start_value, int) and isinstance(end_value, int):
                matched_speakers = set(
                    session.scalars(
                        select(SpeakerTurn.speaker_id).where(
                            SpeakerTurn.video_id == video_id,
                            SpeakerTurn.start_ms <= end_value,
                            SpeakerTurn.end_ms >= start_value,
                        )
                    ).all()
                )
                if len(matched_speakers) == 1:
                    source_speaker_ids.update(matched_speakers)
                    matched_speaker_count += 1
        source_speaker_id = (
            next(iter(source_speaker_ids))
            if len(source_speaker_ids) == 1 and matched_speaker_count == len(evidence_items)
            else None
        )
        existing = session.scalar(
            select(DefinitionCandidate).where(
                DefinitionCandidate.concept_key == concept_key,
                DefinitionCandidate.source_video_id == video_id,
                DefinitionCandidate.definition_hash == definition_hash,
            )
        )
        if existing is None:
            latest = (
                session.scalar(
                    select(func.max(DefinitionCandidate.version_number)).where(
                        DefinitionCandidate.concept_key == concept_key,
                        DefinitionCandidate.source_video_id == video_id,
                    )
                )
                or 0
            )
            candidate = DefinitionCandidate(
                concept_key=concept_key,
                version_number=latest + 1,
                source_video_id=video_id,
                source_speaker_id=source_speaker_id,
                status="research_candidate",
                summary=f"Evidence-derived candidate for {concept_key.upper()}; not yet verified.",
                conditions=dimensions,
                exceptions=sorted(set(exceptions)),
                dimensions=dimensions,
                evidence_count=len(evidence_items),
                definition_hash=definition_hash,
                confidence=min(0.65, 0.15 + 0.1 * len(dimensions) + 0.03 * len(evidence_items)),
            )
            session.add(candidate)
            session.flush()
        else:
            candidate = existing

        for item in evidence_items:
            speaker_id = None
            start_ms, end_ms = item["start_ms"], item["end_ms"]
            if isinstance(start_ms, int) and isinstance(end_ms, int):
                overlapping_speakers = set(
                    session.scalars(
                        select(SpeakerTurn.speaker_id).where(
                            SpeakerTurn.video_id == video_id,
                            SpeakerTurn.start_ms <= end_ms,
                            SpeakerTurn.end_ms >= start_ms,
                        )
                    ).all()
                )
                speaker_id = (
                    next(iter(overlapping_speakers)) if len(overlapping_speakers) == 1 else None
                )
            visual_event_ids: list[int] = []
            if isinstance(start_ms, int) and isinstance(end_ms, int):
                visual_event_ids = list(
                    session.scalars(
                        select(VideoEvent.id)
                        .where(
                            VideoEvent.video_id == video_id,
                            VideoEvent.event_type == "chart_viewport_shift_candidate",
                            VideoEvent.timestamp_ms >= max(0, start_ms - 15000),
                            VideoEvent.timestamp_ms <= end_ms + 15000,
                        )
                        .order_by(VideoEvent.timestamp_ms)
                        .limit(5)
                    ).all()
                )
            evidence_kind = item["label"]
            evidence_exists = session.scalar(
                select(DefinitionEvidence.id).where(
                    DefinitionEvidence.definition_id == candidate.id,
                    DefinitionEvidence.segment_index == item["segment_index"],
                    DefinitionEvidence.evidence_kind == evidence_kind,
                )
            )
            if evidence_exists is None:
                session.add(
                    DefinitionEvidence(
                        definition_id=candidate.id,
                        source_video_id=video_id,
                        segment_index=item["segment_index"],
                        start_ms=start_ms if isinstance(start_ms, int) else None,
                        end_ms=end_ms if isinstance(end_ms, int) else None,
                        speaker_id=speaker_id,
                        quote=item["quote"],
                        evidence_kind=evidence_kind,
                        dimensions=item["dimensions"],
                        chart_event_ids=visual_event_ids,
                    )
                )
            example_exists = session.scalar(
                select(DefinitionExample.id).where(
                    DefinitionExample.definition_id == candidate.id,
                    DefinitionExample.start_ms == (start_ms if isinstance(start_ms, int) else None),
                    DefinitionExample.quote == item["quote"],
                )
            )
            if example_exists is None:
                session.add(
                    DefinitionExample(
                        definition_id=candidate.id,
                        source_video_id=video_id,
                        start_ms=start_ms if isinstance(start_ms, int) else None,
                        end_ms=end_ms if isinstance(end_ms, int) else None,
                        label={
                            "definition": "positive",
                            "negative_example": "negative",
                            "explanation": "ambiguous",
                        }[evidence_kind],
                        quote=item["quote"],
                        observed_conditions=item["dimensions"],
                        review_status="needs_review",
                    )
                )
        candidate.evidence_count = len(evidence_items)
        created.append(
            {
                "definition_id": candidate.id,
                "concept_key": concept_key,
                "version_number": candidate.version_number,
                "status": candidate.status,
                "evidence_count": candidate.evidence_count,
                "dimensions": candidate.dimensions,
                "definition_hash": candidate.definition_hash,
            }
        )
    session.flush()
    return {
        **observations,
        "candidates": created,
        "candidate_count": len(created),
        "interpretation_status": "research_only_unverified",
    }


def _score_labelled_examples(
    labelled_examples: list[dict[str, Any]], *, min_samples: int
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for index, item in enumerate(labelled_examples):
        if (
            not isinstance(item, dict)
            or type(item.get("detected")) is not bool
            or type(item.get("ground_truth")) is not bool
        ):
            raise ValueError(
                f"Validation example {index} requires boolean detected and ground_truth."
            )
        detected, truth = item["detected"], item["ground_truth"]
        if detected and truth:
            tp += 1
        elif detected:
            fp += 1
        elif truth:
            fn += 1
        else:
            tn += 1
    count = len(labelled_examples)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    positive = tp + fn
    negative = tn + fp
    enough = count >= min_samples and positive >= 5 and negative >= 5
    passed = enough and precision >= 0.90 and recall >= 0.80 and specificity >= 0.90
    return {
        "sample_count": count,
        "positive_count": positive,
        "negative_count": negative,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "specificity": round(specificity, 6),
        "f1": round(f1, 6),
        "status": "passed" if passed else ("insufficient_data" if not enough else "failed"),
    }


def calculate_validation_metrics(
    labelled_examples: list[dict[str, Any]], *, min_samples: int = 30
) -> dict[str, Any]:
    """Score independently labelled examples and report timeframe/trend strata."""
    if not isinstance(labelled_examples, list) or not labelled_examples:
        raise ValueError("At least one labelled validation example is required.")
    sample_ids = [item.get("sample_id") for item in labelled_examples if isinstance(item, dict)]
    if len(sample_ids) != len(labelled_examples) or any(
        not isinstance(value, str) or not value.strip() for value in sample_ids
    ):
        raise ValueError("Every validation example requires a non-empty sample_id.")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Validation sample_id values must be unique.")
    overall = _score_labelled_examples(labelled_examples, min_samples=min_samples)
    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in labelled_examples:
        timeframe = str(item.get("timeframe") or "unspecified").upper()
        trend = str(item.get("trend_context") or "unspecified").casefold()
        strata[f"timeframe:{timeframe}"].append(item)
        strata[f"trend:{trend}"].append(item)
    stratified = {
        key: _score_labelled_examples(items, min_samples=min_samples)
        for key, items in sorted(strata.items())
    }
    return {
        **overall,
        "minimum_sample_count": min_samples,
        "thresholds": {"precision": 0.90, "recall": 0.80, "specificity": 0.90},
        "stratified_metrics": stratified,
        "ground_truth_source": "caller_supplied_labelled_dataset",
    }
