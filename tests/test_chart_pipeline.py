from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from trading_intelligence.video.chart_axis import (
    calibrate_time_axis,
    reconstruct_ohlc_candidates,
)  # noqa: E402
from trading_intelligence.video.candle_geometry import extract_candle_geometry  # noqa: E402
from trading_intelligence.video.chart_matching import calibrate_price_axis  # noqa: E402
from trading_intelligence.video.chart_pipeline import analyze_chart_image  # noqa: E402


def _chart(path: Path) -> None:
    image = np.full((240, 360, 3), 245, dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (340, 220), (30, 30, 30), 2)
    cv2.line(image, (100, 45), (100, 170), (30, 180, 30), 2)
    cv2.rectangle(image, (94, 90), (106, 140), (30, 180, 30), -1)
    assert cv2.imwrite(str(path), image)


def test_pipeline_uses_explicit_roi_and_persists_review_evidence(tmp_path) -> None:
    image_path = tmp_path / "chart.png"
    evidence_path = tmp_path / "evidence.json"
    _chart(image_path)

    result = analyze_chart_image(
        str(image_path),
        roi={"x": 70, "y": 30, "width": 60, "height": 150},
        evidence_path=str(evidence_path),
        provenance={"video_id": "test-video", "frame_index": 7},
    )

    assert result["status"] == "needs_review"
    assert result["geometry"]["candidate_count"] == 1
    assert result["reconstruction"] is None
    assert evidence_path.is_file()
    assert result["evidence"]["overall_status"] == "needs_review"


def test_pipeline_does_not_auto_select_ambiguous_roi(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "chart.png"
    _chart(image_path)

    monkeypatch.setattr(
        "trading_intelligence.video.chart_pipeline.detect_chart_regions",
        lambda _: {
            "regions": [
                {"x": 10, "y": 10, "width": 100, "height": 100},
                {"x": 120, "y": 10, "width": 100, "height": 100},
            ],
            "status": "needs_review",
        },
    )

    result = analyze_chart_image(str(image_path))

    assert result["status"] == "needs_roi_review"
    assert result["geometry"] is None



def test_pipeline_verifies_complete_reconstruction_against_mt5(tmp_path) -> None:
    image_path = tmp_path / "chart.png"
    _chart(image_path)
    roi = {"x": 80, "y": 30, "width": 40, "height": 160}
    price_anchors = [
        {"pixel_y": 44, "price": 1.2},
        {"pixel_y": 171, "price": 0.9},
    ]
    time_anchors = [
        {"pixel_x": 90, "market_time": "2026-12-08T10:00:00Z"},
        {"pixel_x": 110, "market_time": "2026-12-08T10:01:00Z"},
    ]
    geometry = extract_candle_geometry(str(image_path), roi=roi)
    reconstruction = reconstruct_ohlc_candidates(
        geometry["candles"],
        price_calibration=calibrate_price_axis(price_anchors),
        time_calibration=calibrate_time_axis(time_anchors),
        timeframe_seconds=60,
        color_direction_map={"bullish_color_candidate": "bullish"},
    )
    expected = reconstruction["candles"][0]
    mt5_bar = {
        "timestamp": expected["timestamp"],
        "symbol": "TEST",
        "open": expected["open"],
        "high": expected["high"],
        "low": expected["low"],
        "close": expected["close"],
    }

    result = analyze_chart_image(
        str(image_path),
        roi=roi,
        price_axis_anchors=price_anchors,
        time_axis_anchors=time_anchors,
        timeframe_seconds=60,
        color_direction_map={"bullish_color_candidate": "bullish"},
        mt5_candles=[mt5_bar],
        price_tolerance=1e-9,
        evidence_path=str(tmp_path / "verified-evidence.json"),
    )

    assert result["status"] == "verified"
    assert result["mt5_verification"]["matched_count"] == 1
    assert result["evidence"]["overall_status"] == "verified"
