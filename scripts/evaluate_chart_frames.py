from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from trading_intelligence.video.chart_price_axis import calibrate_chart_price_axis
from trading_intelligence.video.chart_structure import analyze_chart_structure
from trading_intelligence.video.chart_validation import evaluate_chart_frame
from trading_intelligence.video.chart_vision import analyze_chart_frame


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate chart OCR/price candidates against manual screenshot annotations."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("chart-validation-report.json"))
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = manifest.get("frames")
    if not isinstance(frames, list) or not frames:
        parser.error("Manifest must contain a non-empty 'frames' array.")

    reports = []
    for annotation in frames:
        if not isinstance(annotation, dict) or not isinstance(annotation.get("frame"), str):
            parser.error("Every frame entry must include a string 'frame' path.")
        frame_path = (manifest_path.parent / annotation["frame"]).resolve()
        if not frame_path.is_file():
            parser.error(f"Frame image does not exist: {frame_path}")
        ocr = analyze_chart_frame(frame_path)
        structure = analyze_chart_structure(frame_path)
        calibration = calibrate_chart_price_axis(ocr, structure)
        reports.append(evaluate_chart_frame(annotation, calibration))

    output = {
        "dataset": manifest.get("dataset", manifest_path.stem),
        "frame_count": len(reports),
        "frames": reports,
        "interpretation_status": "offline_validation_against_manual_annotations",
        "limitations": [
            "Scores depend on manually supplied annotations and configured matching tolerances.",
            "Unverified image-derived candidates are not broker-verified OHLC or trading signals.",
        ],
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Evaluated {len(reports)} frames; report written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
