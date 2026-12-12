"""Audit video-3 evidence coverage and timestamp domains without asserting alignment.

Example:
    python scripts/audit_video_evidence_alignment.py \
        --ledger data/videos/processed/video_3/observation_ledger.json \
        --zones data/videos/processed/video_3/zone_detection.json \
        --output artifacts/video_3_evidence_alignment_audit.json

This is a diagnostic only: it does not modify source data, label zones, or enable reuse.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

FRAME_NUMBER = re.compile(r"frame_(\d+)", re.IGNORECASE)
REPORT_SCHEMA_VERSION = 1


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _numeric_range(values: list[int | float]) -> list[int | float] | None:
    return [min(values), max(values)] if values else None


def audit_evidence(ledger: dict[str, Any], zones: dict[str, Any]) -> dict[str, Any]:
    """Summarize modality quality and compare frame identifiers without guessing offsets."""
    records = ledger.get("records", [])
    candidates = zones.get("candidates", [])
    if not isinstance(records, list) or not isinstance(candidates, list):
        raise ValueError("Ledger records and zone candidates must be arrays")

    by_modality: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if isinstance(record, dict):
            by_modality.setdefault(str(record.get("modality", "unknown")), []).append(record)

    modality_summary: dict[str, Any] = {}
    for modality, items in sorted(by_modality.items()):
        timestamps = [
            item["timestamp_ms"]
            for item in items
            if isinstance(item.get("timestamp_ms"), (int, float))
        ]
        modality_summary[modality] = {
            "record_count": len(items),
            "timestamp_bases": dict(
                Counter(str(item.get("timestamp_basis", "missing")) for item in items)
            ),
            "evidence_statuses": dict(
                Counter(str(item.get("evidence_status", "missing")) for item in items)
            ),
            "timestamp_range_ms": _numeric_range(timestamps),
        }

    ocr_records = by_modality.get("ocr", [])
    ocr_frame_numbers: set[int] = set()
    ocr_nonempty_text = 0
    ocr_nonempty_words = 0
    ocr_price_candidate_records = 0
    ocr_calibration_accepted = 0
    ocr_calibration_rejected = 0
    ocr_frames_with_candidates = 0
    for record in ocr_records:
        source_id = str(record.get("source_id") or "")
        match = FRAME_NUMBER.search(source_id)
        if match:
            ocr_frame_numbers.add(int(match.group(1)))
        evidence = record.get("evidence")
        if not isinstance(evidence, dict):
            continue
        if str(evidence.get("raw_text") or "").strip():
            ocr_nonempty_text += 1
        if (evidence.get("word_count") or 0) > 0:
            ocr_nonempty_words += 1
        fields = evidence.get("fields")
        if isinstance(fields, dict) and fields.get("price_candidates"):
            ocr_price_candidate_records += 1
        calibration = evidence.get("price_axis_calibration")
        if isinstance(calibration, dict):
            status = calibration.get("status")
            ocr_calibration_accepted += status == "accepted"
            ocr_calibration_rejected += status == "rejected"
        detection = evidence.get("zone_detection")
        if isinstance(detection, dict) and (detection.get("candidate_count") or 0) > 0:
            ocr_frames_with_candidates += 1

    zone_frame_indices = {
        item.get("frame_index")
        for item in candidates
        if isinstance(item, dict) and isinstance(item.get("frame_index"), int)
    }
    zone_times = [
        item["timestamp_ms"]
        for item in candidates
        if isinstance(item, dict) and isinstance(item.get("timestamp_ms"), (int, float))
    ]
    confidences = [
        item["confidence"]
        for item in candidates
        if isinstance(item, dict) and isinstance(item.get("confidence"), (int, float))
    ]

    # The frame index convention is not assumed. Report both possible exact joins.
    exact_same_index = len(zone_frame_indices & ocr_frame_numbers)
    exact_plus_one = len({index + 1 for index in zone_frame_indices} & ocr_frame_numbers)

    visual_records = by_modality.get("visual", [])
    visual_types = Counter(
        str((item.get("evidence") or {}).get("event_type", "missing"))
        for item in visual_records
        if isinstance(item.get("evidence"), dict)
    )

    return {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "status": "diagnostic_only",
        "ledger": {
            "schema_version": ledger.get("schema_version"),
            "timeline_basis": ledger.get("timeline_basis"),
            "market_time_mapping": ledger.get("market_time_mapping"),
            "observation_count_declared": ledger.get("observation_count"),
            "observation_count_actual": len(records),
            "modalities": modality_summary,
        },
        "ocr_quality": {
            "record_count": len(ocr_records),
            "unique_frame_numbers": len(ocr_frame_numbers),
            "records_with_nonempty_raw_text": ocr_nonempty_text,
            "records_with_words": ocr_nonempty_words,
            "records_with_price_candidates": ocr_price_candidate_records,
            "price_axis_calibration_accepted": ocr_calibration_accepted,
            "price_axis_calibration_rejected": ocr_calibration_rejected,
            "records_with_embedded_zone_candidates": ocr_frames_with_candidates,
        },
        "zone_candidates": {
            "schema_version": zones.get("schema_version"),
            "status": zones.get("status"),
            "candidate_count_declared": zones.get("candidate_count"),
            "candidate_count_actual": len(candidates),
            "candidate_kinds": dict(
                Counter(
                    str(item.get("kind", "missing"))
                    for item in candidates
                    if isinstance(item, dict)
                )
            ),
            "candidate_statuses": dict(
                Counter(
                    str(item.get("status", "missing"))
                    for item in candidates
                    if isinstance(item, dict)
                )
            ),
            "unique_frame_indices": len(zone_frame_indices),
            "timestamp_range_ms": _numeric_range(zone_times),
            "confidence_range": _numeric_range(confidences),
        },
        "frame_identifier_comparison": {
            "ocr_frame_number_convention": "parsed from source_id such as frame_000092.jpg",
            "zone_frame_index_convention": (
                "reported as stored; zero/one-based convention not assumed"
            ),
            "exact_index_overlap_count": exact_same_index,
            "exact_index_plus_one_overlap_count": exact_plus_one,
            "ocr_unique_frame_count": len(ocr_frame_numbers),
            "zone_unique_frame_count": len(zone_frame_indices),
            "note": " ".join(
                (
                    "These are identifier overlaps only,",
                    "not proof of timestamp or semantic alignment.",
                )
            ),
        },
        "visual_events": {
            "record_count": len(visual_records),
            "event_types": dict(visual_types),
        },
        "safety": {
            "cross_modality_alignment_performed": False,
            "ground_truth_created": False,
            "zone_reuse_authorized": False,
            "trading_or_execution_enabled": False,
        },
        "limitations": [
            "OCR timestamps use a constant-rate playback estimate while speech and "
            "visual observations use different declared time bases.",
            "Market-time mapping is not established; numeric timestamp overlap "
            "is not proof of synchronization.",
            "All ledger observations and zone candidates remain unverified.",
            "Frame identifier overlap does not establish that a candidate is a "
            "support/resistance zone.",
            "Precision and recall require independently reviewed ground-truth annotations.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit video evidence coverage without asserting cross-modal alignment."
    )
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--zones", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = audit_evidence(_load_json(args.ledger), _load_json(args.zones))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "ocr_quality": report["ocr_quality"],
                "zone_candidates": report["zone_candidates"],
                "frame_identifier_comparison": report["frame_identifier_comparison"],
                "output": str(args.output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
