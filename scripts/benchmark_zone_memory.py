"""Evaluate Zone Memory reuse against a human-labelled screenshot/frame-pair manifest."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from trading_intelligence.video.chart_vision import analyze_chart_frame
from trading_intelligence.video.zone_intelligence import detect_line_candidates
from trading_intelligence.video.zone_memory import lookup_known_zones, remember_zones


def _calibration_signature(calibration: dict[str, Any]) -> str:
    anchors = calibration.get("price_axis_anchors")
    if not isinstance(anchors, list) or len(anchors) < 3:
        return ""
    try:
        normalized_anchors = sorted(
            [
                [round(float(anchor["pixel_y"]), 3), float(anchor["price"])]
                for anchor in anchors
                if isinstance(anchor, dict)
            ]
        )
        if len(normalized_anchors) < 3:
            return ""
        if len({anchor[1] for anchor in normalized_anchors}) < 3:
            return ""
        return json.dumps(
            {
                "calibration_id": calibration["calibration_id"],
                "anchors": normalized_anchors,
                "roi": calibration.get("roi"),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    except (KeyError, TypeError, ValueError):
        return ""


def _inspect_frame(path: Path) -> tuple[dict[str, Any], dict[str, Any], str]:
    ocr = analyze_chart_frame(path)
    calibration = ocr.get("price_axis_calibration") or {}
    if calibration.get("status") != "calibrated_needs_visual_review":
        return {}, calibration, ""
    return detect_line_candidates(path), calibration, _calibration_signature(calibration)


def evaluate_manifest(manifest_path: Path) -> dict[str, Any]:
    """Run isolated pair tests and report false-positive reuse separately from recall."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Manifest must be a JSON object with schema_version=1.")
    pairs = manifest.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Manifest must contain a non-empty pairs list.")

    reports = []
    true_positive = false_positive = true_negative = false_negative = 0
    for index, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            raise ValueError(f"Pair {index} must be a JSON object.")
        required = ("reference_frame", "candidate_frame", "symbol", "timeframe", "should_reuse")
        missing = [field for field in required if field not in pair]
        if missing:
            raise ValueError(f"Pair {index} is missing fields: {', '.join(missing)}")
        if not isinstance(pair["should_reuse"], bool):
            raise ValueError(f"Pair {index} should_reuse must be boolean.")

        reference_path = (manifest_path.parent / str(pair["reference_frame"])).resolve()
        candidate_path = (manifest_path.parent / str(pair["candidate_frame"])).resolve()
        if not reference_path.is_file() or not candidate_path.is_file():
            raise FileNotFoundError(
                f"Pair {index} frame not found: {reference_path} or {candidate_path}"
            )

        reference_geometry, reference_calibration, reference_signature = _inspect_frame(
            reference_path
        )
        candidate_geometry, candidate_calibration, candidate_signature = _inspect_frame(
            candidate_path
        )
        actual_reuse = False
        reason = "calibration_rejected"
        with tempfile.TemporaryDirectory(prefix="zone-memory-pair-") as temporary:
            registry = Path(temporary) / "registry.json"
            if reference_signature and candidate_signature:
                interpretation = pair.get(
                    "interpretation",
                    {
                        "zones": [
                            {
                                "kind": "unknown",
                                "name": "Human-labelled reference zone",
                                "confidence": 0.95,
                            }
                        ],
                        "chart_context": "Human-labelled benchmark reference.",
                    },
                )
                saved = remember_zones(
                    registry,
                    symbol=str(pair["symbol"]),
                    timeframe=str(pair["timeframe"]),
                    geometry=reference_geometry,
                    interpretation=interpretation,
                    video_id=index + 1,
                    frame_index=1,
                    price_scale_signature=reference_signature,
                )
                if saved:
                    match = lookup_known_zones(
                        registry,
                        symbol=str(pair["symbol"]),
                        timeframe=str(pair["timeframe"]),
                        geometry=candidate_geometry,
                        price_scale_signature=candidate_signature,
                    )
                    actual_reuse = match is not None
                    reason = "matched" if actual_reuse else "strict_gate_miss"
                else:
                    reason = "reference_not_cacheable"

        expected = pair["should_reuse"]
        if expected and actual_reuse:
            true_positive += 1
        elif not expected and actual_reuse:
            false_positive += 1
        elif not expected:
            true_negative += 1
        else:
            false_negative += 1
        reports.append(
            {
                "id": pair.get("id", f"pair-{index + 1}"),
                "expected_reuse": expected,
                "actual_reuse": actual_reuse,
                "result": "correct" if expected == actual_reuse else "incorrect",
                "reason": reason,
                "reference_calibration_status": reference_calibration.get("status"),
                "candidate_calibration_status": candidate_calibration.get("status"),
                "reference_calibration_id": reference_calibration.get("calibration_id"),
                "candidate_calibration_id": candidate_calibration.get("calibration_id"),
                "reference_line_count": reference_geometry.get("candidate_count", 0),
                "candidate_line_count": candidate_geometry.get("candidate_count", 0),
                "notes": pair.get("notes", ""),
            }
        )

    negatives = false_positive + true_negative
    positives = true_positive + false_negative
    return {
        "schema_version": 1,
        "benchmark_type": "labelled_zone_memory_frame_pairs",
        "manifest": str(manifest_path),
        "summary": {
            "pairs": len(reports),
            "true_positive": true_positive,
            "false_positive": false_positive,
            "true_negative": true_negative,
            "false_negative": false_negative,
            "false_positive_rate": false_positive / negatives if negatives else None,
            "reuse_recall": true_positive / positives if positives else None,
            "zero_false_positive_claim_supported": False,
        },
        "pairs": reports,
        "limitations": [
            (
                "Labels must be reviewed by a human; image similarity is not a "
                "ground-truth zone label."
            ),
            (
                "Include adjacent positive pairs and hard negatives with changed scale, "
                "zoom, crop, symbol, timeframe, and drawings."
            ),
            (
                "A small dataset with zero false positives does not prove a zero "
                "population false-positive rate."
            ),
            "OCR-derived calibration remains unverified and should be visually reviewed.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_manifest(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
