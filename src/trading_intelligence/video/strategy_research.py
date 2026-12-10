"""Conservative, evidence-linked strategy research from a video observation ledger.

This stage creates reviewable research artifacts only. It never emits executable
orders or treats transcript mentions/OCR observations as verified market facts.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from trading_intelligence.video.knowledge_context import build_knowledge_context
from trading_intelligence.video.transcript_analysis import analyze_transcript

SCHEMA_VERSION = "video_strategy_research_v2"


def build_strategy_research_report(
    ledger: dict[str, Any],
    *,
    video_id: int,
    video_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize trade-discussion candidates and explicit readiness blockers."""
    if not isinstance(ledger, dict) or not isinstance(ledger.get("records"), list):
        raise ValueError("ledger must contain a records list.")
    if not isinstance(video_id, int) or isinstance(video_id, bool) or video_id < 1:
        raise ValueError("video_id must be a positive integer.")

    records = ledger["records"]
    speech_segments: list[dict[str, Any]] = []
    visual_records: list[dict[str, Any]] = []
    modality_counts: Counter[str] = Counter()
    zone_observations = 0
    calibrated_frames = 0
    visually_verified_calibration_frames = 0
    for record in records:
        if not isinstance(record, dict):
            continue
        modality = str(record.get("modality") or "unknown")
        modality_counts[modality] += 1
        evidence = record.get("evidence")
        if not isinstance(evidence, dict):
            continue
        if modality in {"visual", "ocr"}:
            visual_records.append(
                {
                    "modality": modality,
                    "source_id": record.get("source_id"),
                    "timestamp_ms": record.get("timestamp_ms"),
                    "evidence_status": record.get("evidence_status"),
                    "evidence": evidence,
                }
            )
        if modality == "speech":
            speech_segments.append(
                {
                    "text": evidence.get("text") or evidence.get("original_text") or "",
                    "start_ms": record.get("timestamp_ms"),
                    "end_ms": record.get("end_ms"),
                    "language": evidence.get("language"),
                    "avg_logprob": evidence.get("avg_logprob"),
                    "no_speech_prob": evidence.get("no_speech_prob"),
                }
            )
        nested_payload = evidence.get("payload")
        payload = nested_payload if isinstance(nested_payload, dict) else evidence
        if modality == "ocr":
            calibration = payload.get("price_axis_calibration")
            if isinstance(calibration, dict):
                if calibration.get("status") == "calibrated_needs_visual_review":
                    calibrated_frames += 1
                elif calibration.get("status") in {"calibrated", "verified"}:
                    visually_verified_calibration_frames += 1
        if modality == "visual" and "zone" in payload:
            zone_observations += 1

    transcript_analysis = analyze_transcript(speech_segments)
    metadata = dict(video_metadata or {})
    alignment_window = metadata.get("knowledge_alignment_window_ms", 5000)
    if type(alignment_window) is not int:
        alignment_window = 5000
    trading_knowledge = build_knowledge_context(
        speech_segments,
        visual_records,
        alignment_window_ms=alignment_window,
    )
    market_time = metadata.get("market_time_mapping") or {}
    market_time_verified = (
        isinstance(market_time, dict)
        and market_time.get("status") == "verified"
        and market_time.get("mapping_id")
    )
    broker_reconciliation = metadata.get("broker_reconciliation") or {}
    broker_verified = (
        isinstance(broker_reconciliation, dict)
        and broker_reconciliation.get("status") == "verified"
        and broker_reconciliation.get("reconciliation_id")
    )
    strategy_validation = metadata.get("strategy_validation") or {}
    rules_validated = (
        isinstance(strategy_validation, dict)
        and strategy_validation.get("status") == "validated"
        and strategy_validation.get("validation_id")
    )

    gates = {
        "market_time_mapping": (
            "passed" if market_time_verified else "blocked_missing_verified_market_time"
        ),
        "broker_reconciliation": "passed" if broker_verified else "blocked_missing_broker_evidence",
        "chart_price_calibration": (
            "passed"
            if visually_verified_calibration_frames
            else (
                "review_required" if calibrated_frames else "blocked_missing_calibrated_price_axis"
            )
        ),
        "strategy_rule_validation": (
            "passed" if rules_validated else "blocked_unvalidated_strategy_rules"
        ),
        "backtest": "blocked_until_strategy_rules_and_market_data_are_validated",
        "paper_trading": "disabled",
        "live_execution": "disabled",
    }
    ready_for_backtest = bool(
        market_time_verified
        and broker_verified
        and rules_validated
        and visually_verified_calibration_frames
    )
    gates["backtest"] = (
        "passed"
        if ready_for_backtest
        else "blocked_until_market_data_calibration_and_strategy_rules_are_verified"
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "video_id": video_id,
        "status": "research_only",
        "source_ledger_schema": ledger.get("schema_version"),
        "source_observation_count": len(records),
        "evidence_counts": dict(sorted(modality_counts.items())),
        "trading_knowledge": trading_knowledge,
        "transcript_analysis": {
            "segment_count": transcript_analysis["segment_count"],
            "review_required_segment_count": transcript_analysis["review_required_segment_count"],
            "terminology_counts": transcript_analysis["terminology_counts"],
            "trade_event_candidates": transcript_analysis["trade_event_candidates"],
            "candidate_count": transcript_analysis["trade_event_candidate_count"],
        },
        "chart_evidence": {
            "zone_observation_count": zone_observations,
            "price_axis_calibration_frames_needing_review": calibrated_frames,
            "visually_verified_price_axis_calibration_frames": visually_verified_calibration_frames,
        },
        "readiness": {
            "gates": gates,
            "ready_for_backtest": ready_for_backtest,
            "strategy_candidate_status": "unverified_research_candidates",
        },
        "safety": {
            "orders_created": False,
            "paper_trading_enabled": False,
            "live_execution_enabled": False,
            "transcript_mentions_are_not_trade_execution_proof": True,
            "ocr_and_zone_observations_are_not_verified_market_data": True,
        },
        "limitations": [
            "Video playback timestamps are not exchange or broker market timestamps.",
            "Speech terminology and numeric mentions are unverified recognition candidates.",
            "OCR price-axis calibration requires independent visual review.",
            "No strategy edge or profitability is established by this report.",
            "Backtesting requires verified market-time mapping, broker evidence, "
            "and validated rules.",
        ],
    }
