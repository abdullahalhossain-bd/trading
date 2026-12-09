"""Benchmark chart extraction on sampled video frames against broker OHLC exports."""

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


def _load_broker_csv(path: Path, symbol: str) -> list[dict[str, Any]]:
    candles = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            row_symbol = row.get("symbol", "").strip()
            if row_symbol and row_symbol.casefold() != symbol.casefold():
                continue
            timestamp = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
            if timestamp.tzinfo is None:
                raise ValueError("Broker CSV timestamps must include timezone or Z.")
            candle = {"timestamp": timestamp.astimezone(UTC).isoformat()}
            for field in ("open", "high", "low", "close"):
                candle[field] = float(row[field])
            if row_symbol:
                candle["symbol"] = row_symbol
            candles.append(candle)
    if not candles:
        raise ValueError(f"No broker CSV candles found for symbol {symbol}.")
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
    required = ("broker", "symbol", "timeframe_seconds", "price_axis_anchors")
    missing = [key for key in required if key not in config]
    if missing or ("time_axis_anchors" not in config and "frame_overrides" not in config):
        raise ValueError(
            "Calibration requires broker, symbol, timeframe, price anchors "
            "and time anchors or frame overrides."
        )
    frames = sorted(frame_dir.glob("frame_*.jpg"))[::every_n][:limit]
    if not frames:
        raise ValueError(f"No sampled frame_*.jpg files found in {frame_dir}")

    reports = []
    for frame in frames:
        frame_config = {**config, **config.get("frame_overrides", {}).get(frame.name, {})}
        if "time_axis_anchors" not in frame_config:
            reports.append({"frame": frame.name, "status": "needs_frame_time_calibration"})
            continue
        result = analyze_chart_image(
            str(frame),
            roi=frame_config.get("roi"),
            price_axis_anchors=frame_config["price_axis_anchors"],
            time_axis_anchors=frame_config["time_axis_anchors"],
            timeframe_seconds=int(frame_config["timeframe_seconds"]),
            color_direction_map=frame_config.get("color_direction_map"),
            mt5_candles=broker_candles,
            price_tolerance=float(frame_config.get("price_tolerance", 0.0)),
            provenance={
                "broker": frame_config["broker"],
                "symbol": frame_config["symbol"],
                "timeframe_seconds": frame_config["timeframe_seconds"],
                "frame_file": frame.name,
                "calibration_id": frame_config.get("calibration_id"),
            },
        )
        verification = result.get("mt5_verification") or {}
        errors = [
            item["max_ohlc_error"]
            for item in verification.get("results", [])
            if item.get("max_ohlc_error") is not None
        ]
        reports.append(
            {
                "frame": frame.name,
                "status": result["status"],
                "candidate_count": (result.get("geometry") or {}).get("candidate_count", 0),
                "matched_count": verification.get("matched_count", 0),
                "match_ratio": verification.get("match_ratio", 0.0),
                "ohlc_mae": statistics.fmean(errors) if errors else None,
                "max_ohlc_error": max(errors) if errors else None,
                "roi": result.get("selected_roi"),
                "ocr_error": result.get("ocr_error"),
            }
        )

    ratios = [row["match_ratio"] for row in reports if row.get("candidate_count")]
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
            (
                "Moving charts require frame-specific time-axis anchors; "
                "static anchors are not reused silently."
            ),
            "Broker CSV must use exact bar-open timestamps and broker-native OHLC prices.",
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
    config = _load_json(args.calibration)
    report = run_benchmark(
        args.frame_dir,
        config,
        _load_broker_csv(args.broker_csv, str(config["symbol"])),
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
