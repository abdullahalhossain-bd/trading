"""Diagnose OCR price-axis candidate loss without changing calibration decisions.

This report mirrors the extractor's candidate gates and is diagnostic-only.
It never changes the observation ledger or authorizes Zone Memory reuse.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from trading_intelligence.video.price_axis_calibration import (
    extract_price_axis_calibration,
)


def _number(raw_text: Any) -> float | None:
    raw = str(raw_text or "").strip().replace(" ", "")
    if "," in raw and "." in raw:
        raw = raw.replace(",", "")
    elif "," in raw:
        decimal_digits = len(raw.rsplit(",", 1)[-1])
        raw = raw.replace(",", ".") if decimal_digits != 3 else raw.replace(",", "")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value == value and abs(value) != float("inf") else None


def diagnose_record(record: dict[str, Any], *, min_confidence: float = 0.45) -> dict[str, Any]:
    evidence = record.get("evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    words = evidence.get("words")
    words = words if isinstance(words, list) else []
    try:
        image_width = int(evidence.get("image_width") or 0)
        image_height = int(evidence.get("image_height") or 0)
    except (TypeError, ValueError, OverflowError):
        image_width = image_height = 0

    counts: Counter[str] = Counter()
    candidates: list[dict[str, Any]] = []
    if image_width <= 0 or image_height <= 0:
        calibration = {
            "status": "rejected",
            "reason": "invalid_image_dimensions_or_ocr_words",
        }
    else:
        for word in words:
            counts["words_total"] += 1
            if not isinstance(word, dict) or not isinstance(word.get("box"), dict):
                counts["invalid_box"] += 1
                continue
            box = word["box"]
            try:
                left = float(box["left"])
                top = float(box["top"])
                width = float(box["width"])
                height = float(box["height"])
                confidence = float(word.get("confidence", 0))
            except (KeyError, TypeError, ValueError):
                counts["invalid_box"] += 1
                continue
            if (
                not all(
                    value == value and abs(value) != float("inf")
                    for value in (left, top, width, height, confidence)
                )
                or width <= 0
                or height <= 0
            ):
                counts["invalid_box"] += 1
                continue
            counts["valid_geometry"] += 1
            if confidence < min_confidence:
                counts["below_confidence"] += 1
                continue
            counts["confidence_pass"] += 1
            center_x = left + width / 2
            center_y = top + height / 2
            if center_x < image_width * 0.90 or left + width < image_width * 0.96:
                counts["outside_right_axis_strip"] += 1
                continue
            counts["right_axis_strip_pass"] += 1
            if not image_height * 0.03 <= center_y <= image_height * 0.97:
                counts["outside_vertical_bounds"] += 1
                continue
            counts["vertical_bounds_pass"] += 1
            price = _number(word.get("text"))
            if price is None:
                counts["non_numeric_right_axis_text"] += 1
                continue
            counts["numeric_right_axis_candidates"] += 1
            candidates.append(
                {
                    "text": str(word.get("text", "")),
                    "pixel_y": round(center_y, 2),
                    "price": price,
                    "confidence": round(confidence, 4),
                }
            )

        candidates.sort(key=lambda item: item["pixel_y"])
        groups: list[list[dict[str, Any]]] = []
        for candidate in candidates:
            if groups and candidate["pixel_y"] - groups[-1][-1]["pixel_y"] <= max(
                2.0, image_height * 0.004
            ):
                groups[-1].append(candidate)
            else:
                groups.append([candidate])
        anchors = [
            {
                "pixel_y": round(median(item["pixel_y"] for item in group), 2),
                "price": median(item["price"] for item in group),
                "confidence": round(median(item["confidence"] for item in group), 4),
                "raw_texts": [item["text"] for item in group],
            }
            for group in groups
        ]
        counts["merged_axis_labels"] = len(anchors)
        counts["distinct_prices"] = len({item["price"] for item in anchors})
        if len(anchors) < 3:
            local_reason = "fewer_than_three_distinct_axis_labels"
        elif len({round(item["price"], 10) for item in anchors}) < 3:
            local_reason = "fewer_than_three_distinct_prices"
        elif any(
            anchors[index + 1]["pixel_y"] - anchors[index]["pixel_y"] < image_height * 0.02
            for index in range(len(anchors) - 1)
        ):
            local_reason = "axis_labels_too_close"
        else:
            local_reason = None
        calibration = extract_price_axis_calibration(
            words,
            image_width=image_width,
            image_height=image_height,
            min_confidence=min_confidence,
        )
        counts["locally_predicted_early_rejection"] += int(local_reason is not None)
        if local_reason and calibration.get("reason") != local_reason:
            counts["diagnostic_extractor_disagreement"] += 1

    return {
        "frame": str(record.get("source_id") or evidence.get("frame") or "unknown"),
        "width": image_width,
        "height": image_height,
        "word_count": len(words),
        "stage_counts": dict(counts),
        "candidate_labels": anchors if image_width > 0 and image_height > 0 else [],
        "calibration_candidate_anchors": calibration.get("candidate_anchors", []),
        "conflicting_ocr_rows": calibration.get("conflicting_rows", []),
        "calibration_status": calibration.get("status"),
        "calibration_reason": calibration.get("reason"),
        "calibration_quality": calibration.get("quality"),
    }


def build_report(ledger: dict[str, Any], *, sample_limit: int = 5) -> dict[str, Any]:
    records = ledger.get("records")
    if not isinstance(records, list):
        raise ValueError("Ledger must contain a records list.")
    ocr_records = [
        item for item in records if isinstance(item, dict) and item.get("modality") == "ocr"
    ]
    diagnosed = [diagnose_record(record) for record in ocr_records]
    rejection_counts = Counter(str(item["calibration_reason"] or "none") for item in diagnosed)
    stage_totals: Counter[str] = Counter()
    for item in diagnosed:
        stage_totals.update(item["stage_counts"])

    samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in diagnosed:
        reason = str(item["calibration_reason"] or "none")
        if len(samples[reason]) < sample_limit:
            samples[reason].append(
                {
                    "frame": item["frame"],
                    "word_count": item["word_count"],
                    "stage_counts": item["stage_counts"],
                    "candidate_labels": item["candidate_labels"][:20],
                    "calibration_quality": item["calibration_quality"],
                }
            )

    return {
        "status": "diagnostic_only",
        "source_ocr_record_count": len(ocr_records),
        "rejection_reason_counts": dict(rejection_counts),
        "candidate_stage_totals": dict(stage_totals),
        "samples_by_rejection_reason": dict(samples),
        "warning": (
            "Candidate counts are OCR diagnostics, not ground truth. "
            "No threshold is changed and no calibration or Zone Memory reuse is authorized."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sample-limit", type=int, default=5)
    args = parser.parse_args()
    if args.sample_limit < 1:
        raise SystemExit("--sample-limit must be at least 1")
    ledger = json.loads(args.ledger.read_text(encoding="utf-8"))
    if not isinstance(ledger, dict):
        raise SystemExit("Ledger root must be a JSON object.")
    report = build_report(ledger, sample_limit=args.sample_limit)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
