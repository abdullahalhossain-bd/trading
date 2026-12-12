"""Multi-anchor video-to-market clock calibration with fail-closed drift checks.

The calibration maps media playback milliseconds to UTC market time using
independently verified chart-clock anchors. It never treats upload time as
recording time and never extrapolates beyond the observed anchor interval.
"""

from __future__ import annotations

from datetime import UTC, datetime
from math import isfinite
from statistics import median
from typing import Any


class MarketClockCalibrationError(ValueError):
    """Raised when clock anchors cannot support a trustworthy mapping."""


def _utc_epoch_ms(value: object) -> int:
    if not isinstance(value, str):
        raise MarketClockCalibrationError("market_time_utc must be an ISO-8601 string.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise MarketClockCalibrationError("market_time_utc must be valid ISO-8601.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise MarketClockCalibrationError("market_time_utc must include a timezone offset.")
    return round(parsed.astimezone(UTC).timestamp() * 1000)


def _validate_positive_number(value: object, field: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MarketClockCalibrationError(f"{field} must be a finite number.")
    result = float(value)
    if not isfinite(result) or (result < 0 if allow_zero else result <= 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise MarketClockCalibrationError(f"{field} must be finite and {qualifier}.")
    return result


def calibrate_video_market_clock(
    anchors: list[dict[str, Any]],
    *,
    max_drift_ppm: float = 2_000,
    max_residual_ms: float = 1_500,
    min_anchors: int = 3,
) -> dict[str, Any]:
    """Fit a robust affine media-ms -> UTC-ms clock using verified anchors.

    Anchor fields: video_timestamp_ms, market_time_utc, source_id, verified.
    Only explicitly verified anchors participate. A Theil-Sen slope and median
    intercept limit the influence of a single bad chart-clock observation.
    At least three inliers are required so residual quality is measurable.
    """
    drift_limit = _validate_positive_number(max_drift_ppm, "max_drift_ppm", allow_zero=True)
    residual_limit = _validate_positive_number(
        max_residual_ms, "max_residual_ms", allow_zero=True
    )
    if isinstance(min_anchors, bool) or not isinstance(min_anchors, int) or min_anchors < 3:
        raise MarketClockCalibrationError("min_anchors must be an integer of at least 3.")
    if not isinstance(anchors, list):
        raise MarketClockCalibrationError("anchors must be a list.")

    points: list[dict[str, Any]] = []
    seen_video_times: set[int] = set()
    seen_source_ids: set[str] = set()
    for index, anchor in enumerate(anchors):
        if not isinstance(anchor, dict):
            raise MarketClockCalibrationError(f"Anchor {index} must be an object.")
        if anchor.get("verified") is not True:
            continue
        video_ms = anchor.get("video_timestamp_ms")
        if isinstance(video_ms, bool) or not isinstance(video_ms, int) or video_ms < 0:
            raise MarketClockCalibrationError(
                f"Verified anchor {index} needs non-negative integer video_timestamp_ms."
            )
        if video_ms in seen_video_times:
            raise MarketClockCalibrationError(
                "Verified anchors contain duplicate video timestamps."
            )
        seen_video_times.add(video_ms)
        source_id = anchor.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            raise MarketClockCalibrationError(f"Verified anchor {index} needs a source_id.")
        if source_id in seen_source_ids:
            raise MarketClockCalibrationError("Verified anchors contain duplicate source IDs.")
        seen_source_ids.add(source_id)
        points.append(
            {
                "video_ms": video_ms,
                "market_ms": _utc_epoch_ms(anchor.get("market_time_utc")),
                "source_id": source_id,
            }
        )

    points.sort(key=lambda point: point["video_ms"])
    if len(points) < min_anchors:
        return {
            "status": "unresolved",
            "reason": "insufficient_verified_anchors",
            "verified_anchor_count": len(points),
            "required_anchor_count": min_anchors,
            "market_time_verified": False,
        }

    slopes = [
        (right["market_ms"] - left["market_ms"]) / (right["video_ms"] - left["video_ms"])
        for index, left in enumerate(points)
        for right in points[index + 1 :]
    ]
    slope = median(slopes)
    if not isfinite(slope) or slope <= 0:
        return {
            "status": "rejected",
            "reason": "non_positive_clock_rate",
            "market_time_verified": False,
        }
    intercept = median(point["market_ms"] - slope * point["video_ms"] for point in points)
    residuals = [
        abs(point["market_ms"] - (slope * point["video_ms"] + intercept))
        for point in points
    ]
    inliers = [
        point for point, residual in zip(points, residuals, strict=True)
        if residual <= residual_limit
    ]
    outliers = [
        point["source_id"] for point, residual in zip(points, residuals, strict=True)
        if residual > residual_limit
    ]
    if len(inliers) < min_anchors:
        return {
            "status": "rejected",
            "reason": "anchor_residuals_exceed_limit",
            "verified_anchor_count": len(points),
            "inlier_count": len(inliers),
            "outlier_source_ids": outliers,
            "max_residual_ms": max(residuals),
            "market_time_verified": False,
        }

    # Refit after excluding outliers; keep the original fit only if the refit
    # remains positive and its inlier residuals still satisfy the declared gate.
    inlier_slopes = [
        (right["market_ms"] - left["market_ms"]) / (right["video_ms"] - left["video_ms"])
        for index, left in enumerate(inliers)
        for right in inliers[index + 1 :]
    ]
    slope = median(inlier_slopes)
    intercept = median(point["market_ms"] - slope * point["video_ms"] for point in inliers)
    inlier_residuals = [
        abs(point["market_ms"] - (slope * point["video_ms"] + intercept))
        for point in inliers
    ]
    drift_ppm = (slope - 1.0) * 1_000_000
    if abs(drift_ppm) > drift_limit:
        return {
            "status": "rejected",
            "reason": "clock_drift_exceeds_limit",
            "drift_ppm": drift_ppm,
            "max_drift_ppm": drift_limit,
            "market_time_verified": False,
        }
    max_error = max(inlier_residuals)
    if max_error > residual_limit:
        return {
            "status": "rejected",
            "reason": "refit_residuals_exceed_limit",
            "max_residual_ms": max_error,
            "market_time_verified": False,
        }

    return {
        "status": "calibrated",
        "mapping": "market_utc_ms = intercept_ms + slope * video_timestamp_ms",
        "slope": slope,
        "intercept_ms": intercept,
        "drift_ppm": drift_ppm,
        "max_residual_ms": max_error,
        "verified_anchor_count": len(points),
        "inlier_count": len(inliers),
        "inlier_source_ids": [point["source_id"] for point in inliers],
        "outlier_source_ids": outliers,
        "video_range_ms": [inliers[0]["video_ms"], inliers[-1]["video_ms"]],
        "market_time_verified": True,
        "extrapolation_allowed": False,
    }


def map_video_timestamp_to_market_utc(
    video_timestamp_ms: int, calibration: dict[str, Any]
) -> dict[str, Any]:
    """Map only within the verified anchor span; never extrapolate."""
    if (
        isinstance(video_timestamp_ms, bool)
        or not isinstance(video_timestamp_ms, int)
        or video_timestamp_ms < 0
    ):
        raise MarketClockCalibrationError("video_timestamp_ms must be a non-negative integer.")
    if (
        calibration.get("status") != "calibrated"
        or calibration.get("market_time_verified") is not True
    ):
        return {
            "status": "unresolved",
            "reason": "clock_not_calibrated",
            "market_time_verified": False,
        }
    bounds = calibration.get("video_range_ms")
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise MarketClockCalibrationError("Calibration has no valid video range.")
    if video_timestamp_ms < bounds[0] or video_timestamp_ms > bounds[1]:
        return {
            "status": "out_of_calibration_range",
            "reason": "extrapolation_not_allowed",
            "market_time_verified": False,
        }
    market_ms = calibration["intercept_ms"] + calibration["slope"] * video_timestamp_ms
    if not isfinite(market_ms):
        raise MarketClockCalibrationError("Mapped market timestamp is not finite.")
    mapped = datetime.fromtimestamp(market_ms / 1000, tz=UTC)
    return {
        "status": "mapped",
        "video_timestamp_ms": video_timestamp_ms,
        "market_time_utc": mapped.isoformat(),
        "uncertainty_ms": calibration["max_residual_ms"],
        "drift_ppm": calibration["drift_ppm"],
        "market_time_verified": True,
    }


def enrich_observation_ledger_with_market_clock(
    ledger: dict[str, Any],
    anchors: list[dict[str, Any]],
    *,
    max_drift_ppm: float = 2_000,
    max_residual_ms: float = 1_500,
) -> dict[str, Any]:
    """Attach verified UTC mappings to ledger records without changing playback time."""
    if not isinstance(ledger, dict) or not isinstance(ledger.get("records"), list):
        raise MarketClockCalibrationError("ledger must contain a records list.")
    calibration = calibrate_video_market_clock(
        anchors,
        max_drift_ppm=max_drift_ppm,
        max_residual_ms=max_residual_ms,
    )
    for record in ledger["records"]:
        if not isinstance(record, dict):
            continue
        mapping = map_video_timestamp_to_market_utc(record.get("timestamp_ms"), calibration)
        record["market_time_status"] = mapping["status"]
        if mapping["status"] == "mapped":
            record["market_time_utc"] = mapping["market_time_utc"]
            record["market_time_uncertainty_ms"] = mapping["uncertainty_ms"]
        else:
            record.pop("market_time_utc", None)
            record.pop("market_time_uncertainty_ms", None)
    ledger["market_time_mapping"] = calibration["status"]
    ledger["market_clock_calibration"] = calibration
    return ledger
