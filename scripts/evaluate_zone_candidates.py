"""Evaluate chart-zone candidates on existing frames without running OCR or video ingestion.

Example:
    python scripts/evaluate_zone_candidates.py --frames-dir data/videos/processed/video_3/frames \
        --output artifacts/video_3_zone_review.json

The command reads image files only. It does not access the database, OCR, transcripts,
video decoding, or any trading/execution interface.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from trading_intelligence.video.zone_candidates import detect_horizontal_zone_candidates

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
REPORT_SCHEMA_VERSION = 1


def discover_frames(frames_dir: Path, *, recursive: bool = False) -> list[Path]:
    """Return supported image files in stable, case-insensitive path order."""
    if not frames_dir.is_dir():
        raise NotADirectoryError(f"Frames directory does not exist: {frames_dir}")
    iterator = frames_dir.rglob("*") if recursive else frames_dir.iterdir()
    return sorted(
        (
            path
            for path in iterator
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda path: path.as_posix().casefold(),
    )


def evaluate_frames(
    frames_dir: Path,
    *,
    recursive: bool = False,
) -> dict[str, Any]:
    """Run only the zone-candidate detector and return a JSON-safe report."""
    frame_paths = discover_frames(frames_dir, recursive=recursive)
    results: list[dict[str, Any]] = []
    totals = {
        "candidate_count": 0,
        "probable_gridline_count": 0,
        "probable_overlay_count": 0,
        "dashed_like_group_count": 0,
        "error_count": 0,
    }

    for frame_path in frame_paths:
        try:
            detection = detect_horizontal_zone_candidates(frame_path)
            frame_result = {
                "frame": frame_path.relative_to(frames_dir).as_posix(),
                "status": detection.get("status", "unknown"),
                "detector": detection.get("detector"),
                "candidate_count": int(detection.get("candidate_count", 0)),
                "probable_gridline_count": int(detection.get("probable_gridline_count", 0)),
                "probable_overlay_count": int(detection.get("probable_overlay_count", 0)),
                "dashed_like_group_count": int(detection.get("dashed_like_group_count", 0)),
                "candidates": detection.get("candidates", []),
                "probable_gridlines": detection.get("probable_gridlines", []),
                "probable_overlays": detection.get("probable_overlays", []),
                "viewport": detection.get("viewport"),
                "interpretation_status": detection.get(
                    "interpretation_status", "unverified_cv_candidates"
                ),
                "limitations": detection.get("limitations", []),
            }
            for key in (
                "candidate_count",
                "probable_gridline_count",
                "probable_overlay_count",
                "dashed_like_group_count",
            ):
                totals[key] += frame_result[key]
        except Exception as exc:  # Keep a complete audit of unreadable/problematic frames.
            frame_result = {
                "frame": frame_path.relative_to(frames_dir).as_posix(),
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            totals["error_count"] += 1
        results.append(frame_result)

    detector_names = sorted(
        {
            str(item.get("detector"))
            for item in results
            if item.get("detector")
        }
    )
    return {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "evaluation_mode": "detector_only_existing_frames",
        "source_frames_dir": str(frames_dir),
        "recursive": recursive,
        "frame_count": len(frame_paths),
        "totals": totals,
        "detectors": detector_names,
        "interpretation_status": "unverified_cv_candidates",
        "safety_notice": (
            "All outputs are unverified visual candidates. This report does not classify "
            "support/resistance/supply/demand, establish price values, authorize zone reuse, "
            "or trigger trading."
        ),
        "frames": results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate horizontal chart-zone candidates from existing image frames only; "
            "OCR, transcription, database, and video ingestion are not run."
        )
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        required=True,
        help="Directory containing extracted frames.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Path for the JSON review report."
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Also scan nested directories under --frames-dir.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = evaluate_frames(args.frames_dir, recursive=args.recursive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    totals = report["totals"]
    print(
        f"Evaluated {report['frame_count']} frames: "
        f"{totals['candidate_count']} candidates, "
        f"{totals['probable_gridline_count']} probable gridlines, "
        f"{totals['probable_overlay_count']} probable overlays, "
        f"{totals['error_count']} errors. Report: {args.output}"
    )
    return 1 if totals["error_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
