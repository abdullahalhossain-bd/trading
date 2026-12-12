"""Unit tests for structure_reconciliation.py."""

import json
from pathlib import Path

from trading_intelligence.video.structure_reconciliation import (
    StructureEventRef,
    reconcile_frame_with_market_structure,
    reconstruct_ohlc_from_calibrated_candles,
    save_reconciliation_json,
)


def test_reconstruct_ohlc() -> None:
    candles = [
        {
            "high_price_candidate": 2655.0,
            "low_price_candidate": 2648.0,
            "body_top_price_candidate": 2653.0,
            "body_bottom_price_candidate": 2650.0,
            "color_label": "bullish_color_candidate",
        },
        {
            "high_price_candidate": 2656.0,
            "low_price_candidate": 2649.0,
            "body_top_price_candidate": 2654.0,
            "body_bottom_price_candidate": 2651.0,
            "color_label": "bearish_color_candidate",
        },
    ]
    ohlc, issues = reconstruct_ohlc_from_calibrated_candles(candles)
    assert len(ohlc) == 2
    assert ohlc[0]["open"] == 2650.0 and ohlc[0]["close"] == 2653.0
    assert ohlc[1]["open"] == 2654.0 and ohlc[1]["close"] == 2651.0
    assert issues == []


def test_matched_reconciliation_writes_correct_json(tmp_path: Path | None = None) -> None:
    report = reconcile_frame_with_market_structure(
        video_id=1,
        frame_index=120,
        symbol="XAUUSD",
        timeframe="15m",
        video_event=StructureEventRef(event_type="BOS", direction="BULLISH", level=2652.40),
        our_event=StructureEventRef(event_type="BOS", direction="BULLISH", level=2652.80),
        axis_calibration={"calibrated": True, "inlier_count": 5},
        chart_structure_meta={"accepted_candle_count": 40, "rejected_candle_count": 2},
    )
    assert report.matched is True
    assert report.verdict == "our_code_correct"
    assert report.mismatch_reasons == []

    out_file = (tmp_path or Path(".")) / "reconciliation_test.json"
    save_reconciliation_json([report], out_file)
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["correct_count"] == 1
    assert data["reports"][0]["verdict"] == "our_code_correct"
    out_file.unlink(missing_ok=True)


def test_mismatch_records_reasons() -> None:
    report = reconcile_frame_with_market_structure(
        video_id=2,
        frame_index=310,
        symbol="EURUSD",
        timeframe="1h",
        video_event=StructureEventRef(
            event_type="BOS", direction="BULLISH", level=1.0850, confirmed_by_close=False
        ),
        our_event=StructureEventRef(
            event_type="CHoCH", direction="BEARISH", level=1.0810, confirmed_by_close=True
        ),
        axis_calibration={"calibrated": False, "inlier_count": 2},
    )
    assert report.matched is False
    assert report.verdict == "mismatch"
    codes = {r.code for r in report.mismatch_reasons}
    assert "ocr_price_axis_error" in codes
    assert "direction_or_type_mismatch" in codes
    assert "subjective_trader_drawing" in codes
    assert "price_level_mismatch" in codes
