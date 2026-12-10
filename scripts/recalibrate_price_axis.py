"""Recalculate price-axis calibration from stored OCR words without rerunning OCR.

The source observation ledger is never modified. The output is a separate JSON
artifact suitable for comparing old and new calibration decisions.

Example:
    python scripts/recalibrate_price_axis.py \\\n        --ledger data/videos/processed/video_3/observation_ledger.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from trading_intelligence.video.price_axis_calibration import (
    extract_price_axis_calibration,
)


def _status(value: Any) -> str:
    if not isinstance(value, dict):
        return "missing"
    return str(value.get("status") or "missing")


def recalibrate_ledger(ledger: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a copied ledger with recalculated OCR calibrations and a summary."""
    records = ledger.get("records")
    if not isinstance(records, list):
        raise ValueError("Ledger must contain a records list.")

    output = json.loads(json.dumps(ledger))
    status_before: Counter[str] = Counter()
    status_after: Counter[str] = Counter()
    reasons_after: Counter[str] = Counter()
    transitions: Counter[str] = Counter()
    recalculated = 0
    skipped_missing_words = 0
    errors: list[dict[str, str]] = []

    for record in output["records"]:
        if not isinstance(record, dict) or record.get("modality") != "ocr":
            continue
        evidence = record.get("evidence")
        if not isinstance(evidence, dict):
            evidence = {}
            record["evidence"] = evidence

        old = evidence.get("price_axis_calibration")
        old_status = _status(old)
        status_before[old_status] += 1

        words = evidence.get("words")
        if not isinstance(words, list) or not words:
            skipped_missing_words += 1
            new = {
                "status": "not_recalculated",
                "reason": "missing_stored_ocr_words",
                "calibration_id": None,
            }
        else:
            width = evidence.get("image_width")
            height = evidence.get("image_height")
            try:
                width = int(width)
                height = int(height)
                new = extract_price_axis_calibration(
                    words,
                    image_width=width,
                    image_height=height,
                )
            except (TypeError, ValueError, OverflowError) as exc:
                new = {
                    "status": "not_recalculated",
                    "reason": "invalid_image_dimensions",
                    "detail": str(exc)[:300],
                    "calibration_id": None,
                }
                errors.append(
                    {
                        "frame": str(record.get("source_id") or evidence.get("frame") or "unknown"),
                        "error": str(exc)[:300],
                    }
                )

        evidence["price_axis_calibration_original"] = old
        evidence["price_axis_calibration"] = new
        new_status = _status(new)
        status_after[new_status] += 1
        reasons_after[str(new.get("reason") or "none")] += 1
        transitions[f"{old_status} -> {new_status}"] += 1
        recalculated += old_status != "missing" or bool(words)

    output["price_axis_recalibration"] = {
        "status": "research_only",
        "method": "stored_ocr_words_reprocessed_with_current_extractor",
        "source_ledger_modified": False,
        "interpretation_status": "unverified_ocr_calibration",
    }
    summary = {
        "status": "research_only",
        "ocr_record_count": sum(
            1
            for r in records
            if isinstance(r, dict) and r.get("modality") == "ocr"
        ),
        "recalculated_or_checked_count": recalculated,
        "skipped_missing_words": skipped_missing_words,
        "old_status_counts": dict(status_before),
        "new_status_counts": dict(status_after),
        "new_rejection_reasons": dict(reasons_after),
        "status_transitions": dict(transitions),
        "errors": errors[:100],
        "warning": (
            "A calibrated_needs_visual_review result is not ground truth and must "
            "not authorize Zone Memory reuse or trading actions."
        ),
    }
    return output, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    source = args.ledger.resolve()
    destination = (
        args.output or source.with_name("observation_ledger.recalibrated.json")
    ).resolve()
    if source == destination:
        raise SystemExit("Output must differ from source ledger; refusing to overwrite it.")

    ledger = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(ledger, dict):
        raise SystemExit("Ledger root must be a JSON object.")

    updated, summary = recalibrate_ledger(ledger)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(updated, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)

    summary["source"] = str(source)
    summary["output"] = str(destination)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
