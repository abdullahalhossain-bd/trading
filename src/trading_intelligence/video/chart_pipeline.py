"""Orchestrate chart ROI, OCR, candle geometry, calibration and MT5 verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trading_intelligence.video.candle_geometry import extract_candle_geometry
from trading_intelligence.video.candle_geometry_adapter import geometry_to_candle_shapes
from trading_intelligence.video.chart_axis import reconstruct_ohlc_candidates
from trading_intelligence.video.chart_evidence import persist_chart_evidence
from trading_intelligence.video.chart_matching import match_chart_candles
from trading_intelligence.video.chart_region_detection import detect_chart_regions


def analyze_chart_image(
    image_path: str,
    *,
    price_axis_anchors: list[dict[str, float]] | None = None,
    time_axis_anchors: list[dict[str, Any]] | None = None,
    timeframe_seconds: int | None = None,
    color_direction_map: dict[str, str] | None = None,
    mt5_candles: list[dict[str, Any]] | None = None,
    price_tolerance: float | None = None,
    roi: dict[str, int] | None = None,
    evidence_path: str | None = None,
    provenance: dict[str, Any] | None = None,
    video_timestamp_ms: int | None = None,
) -> dict[str, Any]:
    """Run review-first chart extraction and optionally verify against MT5.

    If no ROI is supplied, heuristic ROI proposals are returned. A single
    proposal is used as a candidate crop; multiple proposals require human
    selection. Calibration anchors and MT5 data are caller-supplied evidence,
    never guessed from OCR.
    """
    roi_detection = None
    selected_roi = roi
    if selected_roi is None:
        roi_detection = detect_chart_regions(image_path)
        regions = roi_detection["regions"]
        if len(regions) == 1:
            selected_roi = regions[0]
        else:
            result = {
                "status": "needs_roi_review",
                "roi_detection": roi_detection,
                "ocr": None,
                "geometry": None,
                "reconstruction": None,
                "mt5_verification": None,
                "limitations": [
                    (
                        "No unique chart ROI was identified; select a plot-area ROI "
                        "before candle extraction."
                    ),
                    "OCR observations and ROI proposals are not verified market data.",
                ],
            }
            if evidence_path:
                result["evidence"] = persist_chart_evidence(
                    evidence_path,
                    source_image_path=image_path,
                    geometry={"status": "not_run", "roi_detection": roi_detection},
                    provenance=provenance,
                )
            return result

    geometry = extract_candle_geometry(image_path, roi=selected_roi)
    video_candle_shapes = geometry_to_candle_shapes(
        geometry["candles"], video_timestamp_ms=video_timestamp_ms
    )
    ocr_result = None
    ocr_error = None
    try:
        from trading_intelligence.video.chart_vision import (
            ChartOCRUnavailableError,
            analyze_chart_frame,
        )

        ocr_result = analyze_chart_frame(Path(image_path))
    except ChartOCRUnavailableError as exc:
        ocr_error = str(exc)

    reconstruction = None
    if price_axis_anchors and time_axis_anchors and timeframe_seconds:
        from trading_intelligence.video.chart_axis import calibrate_time_axis
        from trading_intelligence.video.chart_matching import calibrate_price_axis

        price_calibration = calibrate_price_axis(price_axis_anchors)
        time_calibration = calibrate_time_axis(time_axis_anchors)
        reconstruction = reconstruct_ohlc_candidates(
            geometry["candles"],
            price_calibration=price_calibration,
            time_calibration=time_calibration,
            timeframe_seconds=timeframe_seconds,
            color_direction_map=color_direction_map,
        )

    verification = None
    if mt5_candles is not None and reconstruction is not None and price_tolerance is not None:
        reconstructed = reconstruction["candles"]
        complete = [
            candle
            for candle in reconstructed
            if candle["open"] is not None and candle["close"] is not None
        ]
        if complete and len(complete) == len(reconstructed):
            verification = match_chart_candles(
                complete,
                mt5_candles,
                timeframe_seconds=timeframe_seconds,
                price_tolerance=price_tolerance,
            )
        else:
            verification = {
                "status": "needs_review",
                "matched_count": 0,
                "candidate_count": len(reconstructed),
                "match_ratio": 0.0,
                "reason": "one_or_more_candles_have_incomplete_ohlc",
            }

    status = (
        "verified"
        if verification
        and verification.get("status") == "verified"
        and verification.get("candidate_count") == geometry["candidate_count"]
        else "needs_review"
    )
    result = {
        "status": status,
        "roi_detection": roi_detection,
        "selected_roi": selected_roi,
        "ocr": ocr_result,
        "ocr_error": ocr_error,
        "geometry": geometry,
        "video_candle_shapes": video_candle_shapes,
        "reconstruction": reconstruction,
        "mt5_verification": verification,
        "limitations": [
            (
                "ROI, OCR, pixel geometry and axis calibration are candidate "
                "evidence, not ground truth."
            ),
            (
                "Open/close requires an explicit color convention; monochrome "
                "candles remain incomplete."
            ),
            (
                "MT5 verification requires exact UTC bar-open matches and all "
                "OHLC values within tolerance."
            ),
            "No chart-image output is a trade instruction or profitability claim.",
        ],
    }
    if evidence_path:
        result["evidence"] = persist_chart_evidence(
            evidence_path,
            source_image_path=image_path,
            geometry=geometry,
            reconstruction=reconstruction,
            mt5_verification=verification,
            provenance=provenance,
        )
    return result
