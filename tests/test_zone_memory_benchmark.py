import json
from pathlib import Path

from scripts import benchmark_zone_memory


def test_zone_memory_pair_benchmark_reports_false_positives_and_recall(
    monkeypatch, tmp_path: Path
) -> None:
    reference = tmp_path / "reference.jpg"
    positive = tmp_path / "positive.jpg"
    negative = tmp_path / "negative.jpg"
    false_positive = tmp_path / "false-positive.jpg"
    for path in (reference, positive, negative, false_positive):
        path.write_bytes(b"fixture")

    base_geometry = {
        "candidate_count": 2,
        "segments": [
            {"x1": 0.1, "y1": 0.4, "x2": 0.9, "y2": 0.4, "angle_degrees": 0.0},
            {"x1": 0.1, "y1": 0.7, "x2": 0.9, "y2": 0.7, "angle_degrees": 0.0},
        ],
    }
    jitter_geometry = {
        "candidate_count": 2,
        "segments": [
            {"x1": 0.105, "y1": 0.404, "x2": 0.895, "y2": 0.404, "angle_degrees": 0.0},
            {"x1": 0.105, "y1": 0.704, "x2": 0.895, "y2": 0.704, "angle_degrees": 0.0},
        ],
    }
    different_geometry = {
        "candidate_count": 2,
        "segments": [
            {"x1": 0.1, "y1": 0.52, "x2": 0.9, "y2": 0.52, "angle_degrees": 0.0},
            {"x1": 0.1, "y1": 0.82, "x2": 0.9, "y2": 0.82, "angle_degrees": 0.0},
        ],
    }
    calibration = {"status": "calibrated_needs_visual_review", "calibration_id": "fixture"}

    def inspect(path: Path):
        if path.name == "positive.jpg":
            return jitter_geometry, calibration, "scale-a"
        if path.name == "negative.jpg":
            return different_geometry, calibration, "scale-b"
        return base_geometry, calibration, "scale-a"

    monkeypatch.setattr(benchmark_zone_memory, "_inspect_frame", inspect)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "pairs": [
                    {
                        "id": "positive",
                        "reference_frame": "reference.jpg",
                        "candidate_frame": "positive.jpg",
                        "symbol": "BTCUSD",
                        "timeframe": "15m",
                        "should_reuse": True,
                    },
                    {
                        "id": "negative",
                        "reference_frame": "reference.jpg",
                        "candidate_frame": "negative.jpg",
                        "symbol": "BTCUSD",
                        "timeframe": "15m",
                        "should_reuse": False,
                    },
                    {
                        "id": "false-positive",
                        "reference_frame": "reference.jpg",
                        "candidate_frame": "false-positive.jpg",
                        "symbol": "BTCUSD",
                        "timeframe": "15m",
                        "should_reuse": False,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    report = benchmark_zone_memory.evaluate_manifest(manifest_path)

    assert report["summary"]["true_positive"] == 1
    assert report["summary"]["true_negative"] == 1
    assert report["summary"]["false_positive"] == 1
    assert report["summary"]["false_negative"] == 0
    assert report["summary"]["false_positive_rate"] == 0.5
    assert report["summary"]["reuse_recall"] == 1.0
    assert report["summary"]["zero_false_positive_claim_supported"] is False
