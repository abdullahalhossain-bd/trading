"""Validate manually reviewed chart ground-truth annotation JSON.

This validator is offline and read-only. It never infers labels, timestamps,
frame/transcript links, or permission to reuse zones.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

ANNOTATION_KINDS = {
    "liquidity_sweep",
    "wick_extreme",
    "fib_level",
    "manual_horizontal_level",
    "current_price_line",
    "crosshair",
    "gridline",
    "ui_overlay",
}
REVIEW_STATUSES = {"verified", "uncertain", "needs_more_context"}
SWEEP_DIRECTIONS = {"buy_side", "sell_side"}
NORMALIZED_FIELDS = {
    "y_normalized",
    "tolerance_normalized",
    "wick_extreme_y_normalized",
    "swept_level_y_normalized",
    "fib_anchor_1_y_normalized",
    "fib_anchor_2_y_normalized",
}
HORIZONTAL_TARGET_KINDS = {"fib_level", "manual_horizontal_level"}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_annotation_document(document: Any) -> list[str]:
    """Return deterministic, human-readable validation errors."""
    errors: list[str] = []
    if not isinstance(document, dict):
        return ["document: expected a JSON object"]

    version = document.get("schema_version")
    if version != 1 or isinstance(version, bool):
        errors.append("schema_version: expected integer 1")

    video_id = document.get("video_id")
    if video_id is not None and not isinstance(video_id, str):
        errors.append("video_id: expected a string or null")

    frames = document.get("frames")
    if not isinstance(frames, list):
        return errors + ["frames: expected an array"]

    seen_frames: set[str] = set()
    for frame_index, frame in enumerate(frames):
        prefix = f"frames[{frame_index}]"
        if not isinstance(frame, dict):
            errors.append(f"{prefix}: expected an object")
            continue

        frame_name = frame.get("frame")
        if not isinstance(frame_name, str) or not frame_name.strip():
            errors.append(f"{prefix}.frame: expected a non-empty string")
        elif frame_name in seen_frames:
            errors.append(f"{prefix}.frame: duplicate frame path {frame_name!r}")
        else:
            seen_frames.add(frame_name)

        timestamp = frame.get("timestamp_ms")
        if timestamp is not None and (
            not isinstance(timestamp, int)
            or isinstance(timestamp, bool)
            or timestamp < 0
        ):
            errors.append(
                f"{prefix}.timestamp_ms: expected a non-negative integer or null"
            )

        annotations = frame.get("annotations")
        if not isinstance(annotations, list):
            errors.append(f"{prefix}.annotations: expected an array")
            continue

        seen_ids: set[str] = set()
        for annotation_index, annotation in enumerate(annotations):
            item_prefix = f"{prefix}.annotations[{annotation_index}]"
            if not isinstance(annotation, dict):
                errors.append(f"{item_prefix}: expected an object")
                continue

            annotation_id = annotation.get("id")
            if not isinstance(annotation_id, str) or not annotation_id.strip():
                errors.append(f"{item_prefix}.id: expected a non-empty string")
            elif annotation_id in seen_ids:
                errors.append(
                    f"{item_prefix}.id: duplicate id {annotation_id!r} in frame"
                )
            else:
                seen_ids.add(annotation_id)

            kind = annotation.get("kind")
            if not isinstance(kind, str) or kind not in ANNOTATION_KINDS:
                errors.append(
                    f"{item_prefix}.kind: unsupported annotation kind {kind!r}"
                )

            status = annotation.get("review_status")
            if status is not None and (
                not isinstance(status, str) or status not in REVIEW_STATUSES
            ):
                errors.append(
                    f"{item_prefix}.review_status: unsupported status {status!r}"
                )

            direction = annotation.get("direction")
            if direction is not None and (
                not isinstance(direction, str)
                or direction not in SWEEP_DIRECTIONS
            ):
                errors.append(
                    f"{item_prefix}.direction: expected buy_side or sell_side"
                )

            for field in NORMALIZED_FIELDS:
                value = annotation.get(field)
                if value is not None and (
                    not _is_number(value)
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                ):
                    errors.append(
                        f"{item_prefix}.{field}: expected a finite number "
                        "in [0, 1] or null"
                    )

            ratio = annotation.get("ratio")
            if ratio is not None and (
                not _is_number(ratio) or not math.isfinite(ratio)
            ):
                errors.append(
                    f"{item_prefix}.ratio: expected a finite number or null"
                )

            evidence = annotation.get("transcript_evidence")
            if evidence is not None:
                if not isinstance(evidence, list):
                    errors.append(
                        f"{item_prefix}.transcript_evidence: expected an array or null"
                    )
                    continue
                for evidence_index, excerpt in enumerate(evidence):
                    evidence_prefix = (
                        f"{item_prefix}.transcript_evidence[{evidence_index}]"
                    )
                    if not isinstance(excerpt, dict):
                        errors.append(f"{evidence_prefix}: expected an object")
                        continue

                    start = excerpt.get("start_ms")
                    end = excerpt.get("end_ms")
                    valid_start = (
                        isinstance(start, int)
                        and not isinstance(start, bool)
                        and start >= 0
                    )
                    valid_end = (
                        isinstance(end, int)
                        and not isinstance(end, bool)
                        and end >= 0
                    )
                    if not valid_start:
                        errors.append(
                            f"{evidence_prefix}.start_ms: "
                            "expected a non-negative integer"
                        )
                    if not valid_end:
                        errors.append(
                            f"{evidence_prefix}.end_ms: "
                            "expected a non-negative integer"
                        )
                    if valid_start and valid_end and end < start:
                        errors.append(
                            f"{evidence_prefix}: end_ms must be >= start_ms"
                        )
                    text = excerpt.get("text")
                    if not isinstance(text, str) or not text.strip():
                        errors.append(
                            f"{evidence_prefix}.text: expected a non-empty string"
                        )

    return errors


def summarize_horizontal_targets(document: dict[str, Any]) -> dict[str, int]:
    """Count only measured Fib/manual levels eligible for first-pass line metrics."""
    eligible = 0
    excluded_horizontal = 0
    non_horizontal = 0
    for frame in document.get("frames", []):
        for annotation in frame.get("annotations", []):
            kind = annotation.get("kind")
            if kind in HORIZONTAL_TARGET_KINDS:
                y_value = annotation.get("y_normalized")
                if _is_number(y_value) and 0 <= y_value <= 1:
                    eligible += 1
                else:
                    excluded_horizontal += 1
            else:
                non_horizontal += 1
    return {
        "eligible_horizontal_targets": eligible,
        "horizontal_labels_without_measured_y": excluded_horizontal,
        "non_horizontal_labels_excluded": non_horizontal,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate chart ground-truth JSON; no labels or timestamps "
            "are inferred."
        )
    )
    parser.add_argument("annotation_json", type=Path, help="Path to annotation JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        document = json.loads(args.annotation_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}")
        return 2

    errors = validate_annotation_document(document)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1

    print("Annotation JSON is valid.")
    print(json.dumps(summarize_horizontal_targets(document), indent=2))
    print(
        "Metrics are not computed: detector predictions and human-reviewed labels "
        "must be paired by a separate evaluation step."
    )
    print(
        "Research-only: validation does not authorize zone reuse or trading execution."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
