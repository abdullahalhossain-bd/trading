from __future__ import annotations

import json

import pytest

from trading_intelligence.video.ocr_benchmark import (
    BenchmarkManifestError,
    _character_error_rate,
    _edit_distance,
    _word_error_rate,
    load_manifest,
    score_observations,
    summarize_records,
)


def test_edit_distance_and_character_error_rate() -> None:
    assert _edit_distance("kitten", "sitting") == 3
    assert _character_error_rate("XAUUSD M15", "XAUUSD M5") == pytest.approx(0.1)
    assert _word_error_rate("XAUUSD M15 2345.60", "XAUUSD M5 2345.60") == pytest.approx(
        1 / 3
    )


def test_score_observations_checks_symbol_timeframe_and_prices() -> None:
    result = score_observations(
        {
            "text": "XAUUSDm M15 2345.60 2340.10",
            "symbol": "XAUUSDm",
            "timeframe": "M15",
            "price_labels": ["2,345.60", "2340.10"],
            "boxes": [{"text": "XAUUSDm", "box": [0, 0, 80, 20]}],
        },
        [
            {
                "text": "XAUUSDm",
                "confidence": 0.98,
                "box": [[0, 0], [80, 0], [80, 20], [0, 20]],
            },
            {"text": "M15", "confidence": 0.9, "box": []},
            {"text": "2345.60", "confidence": 0.8, "box": []},
            {"text": "2340.10", "confidence": 0.8, "box": []},
        ],
    )

    assert result["symbol_exact"] is True
    assert result["timeframe_exact"] is True
    assert result["price_label_recall"] == 1.0
    assert result["mean_matched_box_iou"] == 1.0
    assert result["cer"] == 0.0


def test_manifest_resolves_relative_images_and_rejects_missing(tmp_path) -> None:
    image = tmp_path / "chart.png"
    image.write_bytes(b"image")
    manifest = tmp_path / "labels.jsonl"
    manifest.write_text(
        json.dumps({"image": "chart.png", "ground_truth": {"symbol": "XAUUSD"}}),
        encoding="utf-8",
    )

    samples = load_manifest(manifest)
    assert samples[0]["image_path"] == image.resolve()

    manifest.write_text(
        json.dumps({"image": "missing.png", "ground_truth": {}}),
        encoding="utf-8",
    )
    with pytest.raises(BenchmarkManifestError, match="does not exist"):
        load_manifest(manifest)


def test_manifest_requires_ground_truth_object(tmp_path) -> None:
    manifest = tmp_path / "labels.jsonl"
    manifest.write_text('{"image":"chart.png"}', encoding="utf-8")
    with pytest.raises(BenchmarkManifestError, match="ground_truth"):
        load_manifest(manifest)


def test_summary_reports_failures_without_hiding_them() -> None:
    result = summarize_records(
        [
            {
                "engine": "tesseract",
                "variant": "original",
                "status": "ok",
                "cer": 0.1,
                "latency_ms": 20.0,
            },
            {
                "engine": "tesseract",
                "variant": "original",
                "status": "failed",
                "error": "runtime missing",
            },
        ]
    )

    assert result == [
        {
            "engine": "tesseract",
            "variant": "original",
            "samples": 2,
            "successful": 1,
            "failed": 1,
            "mean_cer": 0.1,
            "mean_latency_ms": 20.0,
        }
    ]
