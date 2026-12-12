"""
Chart Vision vs. Market Structure Reconciliation Engine
Compares structure mapping learned/extracted from a TradingView video frame
against our `market_structure.py` output (`analyze_market_structure`) and
writes a structured JSON verification report explaining matches or mismatches.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class MismatchReason:
    code: str
    detail: str


@dataclass(frozen=True)
class StructureEventRef:
    event_type: str  # e.g., "BOS", "i-BOS", "CHoCH", "MSS"
    direction: str  # e.g., "BULLISH", "BEARISH"
    level: float
    confirmed_by_close: bool = True


@dataclass(frozen=True)
class ReconciliationReport:
    video_id: int
    frame_index: int
    symbol: str | None
    timeframe: str | None
    matched: bool
    verdict: Literal["our_code_correct", "mismatch"]
    code_status: Literal["verified_correct", "needs_investigation"]
    price_tolerance_pct: float
    expected_from_video: dict[str, Any]
    our_code_output: dict[str, Any]
    mismatch_reasons: list[MismatchReason] = field(default_factory=list)


def reconstruct_ohlc_from_calibrated_candles(
    calibrated_candles: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[MismatchReason]]:
    """
    Reconstruct full OHLC candles from `chart_price_axis.py` partial_ohlc_candidate items.
    Uses `color_label` (`bullish_color_candidate` / `bearish_color_candidate`) to infer Open/Close.
    """
    ohlc: list[dict[str, Any]] = []
    issues: list[MismatchReason] = []
    ambiguous_count = 0

    for idx, c in enumerate(calibrated_candles):
        high = c.get("high_price_candidate")
        low = c.get("low_price_candidate")
        top = c.get("body_top_price_candidate")
        bottom = c.get("body_bottom_price_candidate")
        color = str(c.get("color_label", "")).lower()

        if None in (high, low, top, bottom):
            ambiguous_count += 1
            continue

        if "bullish" in color:
            open_p, close_p = float(bottom), float(top)
        elif "bearish" in color:
            open_p, close_p = float(top), float(bottom)
        else:
            ambiguous_count += 1
            open_p, close_p = float(bottom), float(top)

        ohlc.append(
            {
                "index": idx,
                "open": open_p,
                "high": float(high),
                "low": float(low),
                "close": close_p,
            }
        )

    if ambiguous_count > 0:
        issues.append(
            MismatchReason(
                code="open_close_reconstruction_error",
                detail=(
                    f"{ambiguous_count} frame candles had missing prices "
                    "or ambiguous bullish/bearish color."
                ),
            )
        )
    return ohlc, issues


def reconcile_frame_with_market_structure(
    *,
    video_id: int,
    frame_index: int,
    symbol: str | None,
    timeframe: str | None,
    video_event: StructureEventRef,
    our_event: StructureEventRef | None,
    axis_calibration: dict[str, Any] | None = None,
    chart_structure_meta: dict[str, Any] | None = None,
    price_tolerance_pct: float = 0.0015,
    right_bars_lag: int = 2,
) -> ReconciliationReport:
    """
    Compare a structure event extracted from a video frame against our `market_structure.py` output.
    Produces a structured report indicating whether our code is correct or why it mismatched.
    """
    reasons: list[MismatchReason] = []

    # 1. Check upstream OCR / price-axis calibration health
    if axis_calibration is not None:
        inliers = int(axis_calibration.get("inlier_count", 0))
        if not axis_calibration.get("calibrated", False) or inliers < 3:
            reasons.append(
                MismatchReason(
                    code="ocr_price_axis_error",
                    detail=(
                        "Price axis calibration unreliable "
                        f"(calibrated={axis_calibration.get('calibrated')}, "
                        f"inliers={inliers})."
                    ),
                )
            )

    # 2. Check OpenCV candle geometry rejection rate
    if chart_structure_meta is not None:
        accepted = int(chart_structure_meta.get("accepted_candle_count", 0))
        rejected = int(chart_structure_meta.get("rejected_candle_count", 0))
        if accepted == 0 or (rejected > accepted):
            reasons.append(
                MismatchReason(
                    code="candle_geometry_rejected",
                    detail=(
                        "High candle rejection in frame "
                        f"(accepted={accepted}, rejected={rejected})."
                    ),
                )
            )

    # 3. Check if our `market_structure.py` emitted a corresponding event
    if our_event is None:
        reasons.append(
            MismatchReason(
                code="pivot_confirmation_lag",
                detail=(
                    "No matching event from our code; pivot may still be "
                    f"waiting for right_bars={right_bars_lag} confirmation."
                ),
            )
        )
        return ReconciliationReport(
            video_id=video_id,
            frame_index=frame_index,
            symbol=symbol,
            timeframe=timeframe,
            matched=False,
            verdict="mismatch",
            code_status="needs_investigation",
            price_tolerance_pct=price_tolerance_pct,
            expected_from_video=asdict(video_event),
            our_code_output={},
            mismatch_reasons=reasons,
        )

    # 4. Compare event type & direction
    if video_event.event_type.upper() != our_event.event_type.upper() or (
        video_event.direction.upper() != our_event.direction.upper()
    ):
        reasons.append(
            MismatchReason(
                code="direction_or_type_mismatch",
                detail=(
                    f"Video showed {video_event.direction} {video_event.event_type}, "
                    f"but our code produced {our_event.direction} {our_event.event_type}."
                ),
            )
        )

    # 5. Compare break confirmation method (wick vs. body close)
    if not video_event.confirmed_by_close and our_event.confirmed_by_close:
        reasons.append(
            MismatchReason(
                code="subjective_trader_drawing",
                detail=(
                    "Video trader marked a wick break, whereas our code requires candle body close."
                ),
            )
        )

    # 6. Compare price level within tolerance
    denom = max(abs(our_event.level), 1e-9)
    diff_pct = abs(video_event.level - our_event.level) / denom
    if diff_pct > price_tolerance_pct:
        reasons.append(
            MismatchReason(
                code="price_level_mismatch",
                detail=(
                    f"Level diff {diff_pct * 100:.3f}% exceeds tolerance "
                    f"{price_tolerance_pct * 100:.3f}% "
                    f"(video={video_event.level}, our_code={our_event.level})."
                ),
            )
        )

    matched = len(reasons) == 0
    return ReconciliationReport(
        video_id=video_id,
        frame_index=frame_index,
        symbol=symbol,
        timeframe=timeframe,
        matched=matched,
        verdict="our_code_correct" if matched else "mismatch",
        code_status="verified_correct" if matched else "needs_investigation",
        price_tolerance_pct=price_tolerance_pct,
        expected_from_video=asdict(video_event),
        our_code_output=asdict(our_event),
        mismatch_reasons=reasons,
    )


def save_reconciliation_json(reports: list[ReconciliationReport], output_path: str | Path) -> Path:
    """Write reconciliation verdicts and mismatch reasons to a JSON file."""
    path = Path(output_path)
    payload = {
        "total_checked": len(reports),
        "correct_count": sum(1 for r in reports if r.matched),
        "mismatch_count": sum(1 for r in reports if not r.matched),
        "reports": [asdict(r) for r in reports],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
