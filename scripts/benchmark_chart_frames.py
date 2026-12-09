"""Benchmark chart extraction on sampled video frames against broker OHLC exports.

Calibration is explicit per broker/symbol/timeframe. This tool never infers
broker timezone, price scale, candle colors, or chart coordinates.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trading_intelligence.video.chart_pipeline import analyze_chart_image


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Calibration config must be a JSON object.")
    return value


def _load_broker_csv(path: Path) -> list[dict[str, Any]]:
    candles = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            timestamp = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
            if timestamp.tzinfo is None:
                raise ValueError("Broker CSV timestamps must include timezone or Z.")
            candle = {"timestamp": timestamp.astimezone(UTC).isoformat()}
            for field in ("open", "high", "low", "close"):
                candle[field] = float(row[field])
            if row.get("symbol"):
                candle["symbol"] = row["symbol"]
            candles.append(candle)
    return candles


def run_benchmark(
    frame_dir: Path,
    config: dict[str, Any],
    broker_candles: list[dict[str, Any]],
    *,
    every_n: int = 1,
    limit: int = 200,
) -> dict[str, Any]:
    if every_n < 1 or limit < 1:
        raise ValueError("every_n and limit must be positive.")
    required = ("broker", "symbol", "timeframe_seconds", "price_axis_anchors", "time_axis_anchors")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing broker calibration fields: {', '.join(missing)}")
    frames = sorted(frame_dir.glob("frame_*.jpg"))[::every_n][:limit]
    if not frames:
        raise ValueError(f"No sampled frame_*.jpg files found in {frame_dir}")

    reports = []
    for frame in frames:
        result = analyze_chart_image(
            str(frame),
            roi=config.get("roi"),
            price_axis_anchors=config["price_axis_anchors"],
            time_axis_anchors=config["time_axis_anchors"],
            timeframe_seconds=int(config["timeframe_seconds"]),
            color_direction_map=config.get("color_direction_map"),
            mt5_candles=broker_candles,
            price_tolerance=float(config.get("price_tolerance", 0.0)),
            provenance={
                "broker": config["broker"],
                "symbol": config["symbol"],
                "timeframe_seconds": config["timeframe_seconds"],
                "frame_file": frame.name,
                "calibration_id": config.get("calibration_id"),
            },
        )
        verification = result.get("mt5_verification") or {}
        reports.append({
            "frame": frame.name,
            "status": result["status"],
            "candidate_count": (result.get("geometry") or {}).get("candidate_count", 0),
            "matched_count": verification.get("matched_count", 0),
            "match_ratio": verification.get("match_ratio", 0.0),
            "max_ohlc_error": max(
                (item.get("max_ohlc_error") or 0.0 for item in verification.get("results", [])),
                default=None,
            ),
            "roi": result.get("selected_roi"),
            "ocr_error": result.get("ocr_error"),
        })

    ratios = [row["match_ratio"] for row in reports if row["candidate_count"]]
    verified = sum(row["status"] == "verified" for row in reports)
    return {
        "schema_version": 1,
        "benchmark_type": "sampled_video_chart_frames",
        "broker": config["broker"],
        "symbol": config["symbol"],
        "timeframe_seconds": config["timeframe_seconds"],
        "calibration_id": config.get("calibration_id"),
        "frame_dir": str(frame_dir),
        "sample_policy": {"every_nth_frame": every_n, "max_frames": limit},
        "summary": {
            "frames_analyzed": len(reports),
            "verified_frames": verified,
            "review_frames": len(reports) - verified,
            "mean_match_ratio": statistics.fmean(ratios) if ratios else 0.0,
        },
        "frames": reports,
        "limitations": [
            "Calibration anchors must be read from the same chart layout and zoom as the frames.",
            "Broker CSV must use exact bar-open timestamps and the broker's native OHLC prices.",
            "No nearest-timestamp matching or timezone guessing is performed.",
            "Results are extraction diagnostics, not trading signals or execution authorization.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--broker-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--every-n", type=int, default=1)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    report = run_benchmark(
        args.frame_dir,
        _load_json(args.calibration),
        _load_broker_csv(args.broker_csv),
        every_n=args.every_n,
        limit=args.limit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
