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

from trading_intelligence.video.transcript_chart_context import transcript_context_for_frame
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
    transcript_segments: list[dict[str, Any]] | None = None,
    frame_times_ms: dict[str, int] | None = None,
    transcript_window_ms: int = 15_000,
) -> dict[str, Any]:
    """Run CV detection and optionally attach time-aligned transcript cues."""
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
            relative_frame = frame_path.relative_to(frames_dir).as_posix()
            frame_result = {
                "frame": relative_frame,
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
            if transcript_segments is not None and frame_times_ms is not None:
                frame_time = frame_times_ms.get(relative_frame, frame_times_ms.get(frame_path.name))
                if frame_time is not None:
                    frame_result["transcript_context"] = transcript_context_for_frame(
                        transcript_segments, frame_time, window_ms=transcript_window_ms
                    )
                else:
                    frame_result["transcript_context"] = {
                        "status": "frame_timestamp_not_provided",
                        "cues": [],
                        "evidence": [],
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
        "transcript_context_enabled": transcript_segments is not None and frame_times_ms is not None,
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
    parser.add_argument(
        "--transcript-json",
        type=Path,
        help="Optional timestamped transcript JSON containing a segments array.",
    )
    parser.add_argument(
        "--frame-times-json",
        type=Path,
        help="Optional JSON mapping frame filename to source-video timestamp_ms.",
    )
    parser.add_argument(
        "--transcript-window-ms",
        type=int,
        default=15_000,
        help="Transcript context window around each frame timestamp (default: 15000).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if bool(args.transcript_json) != bool(args.frame_times_json):
        raise SystemExit("--transcript-json and --frame-times-json must be supplied together.")
    transcript_segments = None
    frame_times_ms = None
    if args.transcript_json:
        transcript_data = json.loads(args.transcript_json.read_text(encoding="utf-8"))
        transcript_segments = transcript_data.get("segments") if isinstance(transcript_data, dict) else transcript_data
        if not isinstance(transcript_segments, list):
            raise SystemExit("Transcript JSON must be a list or an object with a segments list.")
        frame_times_ms = json.loads(args.frame_times_json.read_text(encoding="utf-8"))
        if not isinstance(frame_times_ms, dict) or any(
            not isinstance(value, int) or value < 0 for value in frame_times_ms.values()
        ):
            raise SystemExit("Frame-times JSON must map frame names to non-negative integer timestamp_ms values.")
    report = evaluate_frames(
        args.frames_dir,
        recursive=args.recursive,
        transcript_segments=transcript_segments,
        frame_times_ms=frame_times_ms,
        transcript_window_ms=args.transcript_window_ms,
    )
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
