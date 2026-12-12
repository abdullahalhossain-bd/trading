"""Orchestrate timestamp, optional candle context, and Muse review for one frame."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from trading_intelligence.video.market_data import HistoricalCandleProvider
from trading_intelligence.video.market_structure_context import analyze_frame_market_structure
from trading_intelligence.video.market_time import (
    MarketTimeError,
    compare_axis_candidates_to_candle,
    match_historical_candle,
    resolve_frame_market_time,
)
from trading_intelligence.video.muse_visual_review import review_uncertain_chart_frame


def review_frame_evidence(
    *,
    image_path: str | Path,
    frame_timestamp_ms: int,
    exchange_timezone: str,
    symbol: str,
    timeframe: str,
    timeframe_seconds: int,
    ocr_candidates: list[dict[str, Any]],
    rejection_reason: str | None,
    recording_started_at: str | None = None,
    upload_published_at: str | None = None,
    allow_upload_time_proxy: bool = False,
    candle_provider: HistoricalCandleProvider | None = None,
    muse_api_key: str | None = None,
    muse_model: str | None = None,
    muse_backend: str = "ollama",
    ollama_base_url: str = "http://127.0.0.1:11434",
    muse_timeout_seconds: float = 45,
    frame_pts_mapping_status: str | None = None,
    allow_muse_review: bool = True,
    analyze_structure: bool = False,
    dealing_range: dict[str, Any] | None = None,
    fibonacci_anchors: dict[str, Any] | None = None,
    structure_lookback_bars: int = 200,
) -> dict[str, Any]:
    """Gather independent market context and request Muse only for uncertain frames."""
    try:
        timing = resolve_frame_market_time(
            frame_timestamp_ms=frame_timestamp_ms,
            exchange_timezone=exchange_timezone,
            recording_started_at=recording_started_at,
            upload_published_at=upload_published_at,
            allow_upload_time_proxy=allow_upload_time_proxy,
        )
    except MarketTimeError as exc:
        timing = {
            "status": "unresolved",
            "reason": "invalid_market_time_metadata",
            "detail": str(exc)[:300],
            "market_time_exact": False,
        }
    if timing.get("frame_time_utc") and frame_pts_mapping_status != "mapped":
        timing["status"] = "provisional_frame_timeline"
        timing["market_time_exact"] = False
        timing["warning"] = (
            "Source frame PTS is not verified as mapped; candle alignment is provisional."
        )
    candle_match: dict[str, Any] = {"status": "unavailable"}
    candles: list[dict[str, Any]] = []
    if timing.get("frame_time_utc") and candle_provider is not None:
        frame_time = datetime.fromisoformat(timing["frame_time_utc"])
        lookback_seconds = (
            timeframe_seconds * structure_lookback_bars if analyze_structure else timeframe_seconds
        )
        start = frame_time - timedelta(seconds=lookback_seconds)
        end = frame_time + timedelta(seconds=timeframe_seconds)
        try:
            candles = candle_provider.fetch_candles(
                symbol=symbol,
                start_utc=start.astimezone(UTC),
                end_utc=end.astimezone(UTC),
                timeframe=timeframe,
            )
            candle_match = match_historical_candle(
                candles,
                frame_time_utc=timing["frame_time_utc"],
                timeframe_seconds=timeframe_seconds,
            )
        except Exception as exc:
            candle_match = {
                "status": "failed",
                "reason": str(exc)[:300],
                "source": "historical_candle_provider",
            }
    if (
        analyze_structure
        and timing.get("frame_time_utc")
        and candles
        and candle_match.get("status") in {"matched", "matched_previous_closed_only"}
    ):
        try:
            candle_match["market_structure"] = analyze_frame_market_structure(
                candles,
                frame_time_utc=timing["frame_time_utc"],
                timeframe_seconds=timeframe_seconds,
                dealing_range=dealing_range,
                fibonacci_anchors=fibonacci_anchors,
                lookback_bars=structure_lookback_bars,
                market_time_exact=bool(timing.get("market_time_exact")),
            )
        except (TypeError, ValueError) as exc:
            candle_match["market_structure"] = {
                "status": "failed",
                "reason": str(exc)[:300],
                "interpretation_status": "research_only",
            }
    enriched_candidates = compare_axis_candidates_to_candle(ocr_candidates, candle_match)
    uncertain = bool(rejection_reason) or any(
        item.get("market_context") == "outside_previous_closed_candle_range"
        for item in enriched_candidates
    )
    muse = (
        review_uncertain_chart_frame(
            image_path,
            ocr_candidates=enriched_candidates,
            rejection_reason=rejection_reason,
            candle_context=candle_match,
            api_key=muse_api_key,
            model=muse_model,
            backend=muse_backend,
            ollama_base_url=ollama_base_url,
            timeout_seconds=muse_timeout_seconds,
        )
        if uncertain and allow_muse_review
        else (
            {"status": "skipped", "reason": "review_budget_exhausted"}
            if uncertain
            else {"status": "not_needed", "reason": "no_uncertainty_triggered"}
        )
    )
    return {
        "status": "research_only",
        "market_time": timing,
        "historical_candle": candle_match,
        "ocr_candidates_with_market_context": enriched_candidates,
        "muse_visual_review": muse,
        "safety": {
            "market_data_used_as_context_only": True,
            "muse_used_as_explanation_only": True,
            "ground_truth_created": False,
            "calibration_authorized": False,
            "zone_reuse_authorized": False,
        },
    }
