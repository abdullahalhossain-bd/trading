from datetime import UTC, datetime

import pytest

from trading_intelligence.video.market_clock_calibration import (
    MarketClockCalibrationError,
    calibrate_video_market_clock,
    enrich_observation_ledger_with_market_clock,
    map_video_timestamp_to_market_utc,
)


def _anchors(*, drift_ppm: float = 100.0, outlier_index: int | None = None):
    origin = datetime(2026, 12, 12, 10, 0, tzinfo=UTC)
    slope = 1 + drift_ppm / 1_000_000
    result = []
    for index, video_ms in enumerate((5_000, 105_000, 205_000, 305_000)):
        market_ms = round(origin.timestamp() * 1000 + slope * video_ms)
        if index == outlier_index:
            market_ms += 10_000
        result.append(
            {
                "video_timestamp_ms": video_ms,
                "market_time_utc": datetime.fromtimestamp(market_ms / 1000, UTC).isoformat(),
                "source_id": f"chart-clock-{index}",
                "verified": True,
            }
        )
    return result


def test_multi_anchor_calibration_maps_inside_anchor_range_with_drift():
    calibration = calibrate_video_market_clock(_anchors())
    mapped = map_video_timestamp_to_market_utc(155_000, calibration)

    assert calibration["status"] == "calibrated"
    assert calibration["drift_ppm"] == pytest.approx(100, abs=5)
    assert mapped["status"] == "mapped"
    assert mapped["market_time_verified"] is True
    assert mapped["uncertainty_ms"] <= 1_500


def test_calibration_rejects_one_bad_anchor_and_preserves_its_provenance():
    calibration = calibrate_video_market_clock(_anchors(outlier_index=2))

    assert calibration["status"] == "calibrated"
    assert calibration["outlier_source_ids"] == ["chart-clock-2"]
    assert calibration["inlier_count"] == 3


def test_calibration_requires_three_verified_anchors():
    result = calibrate_video_market_clock(_anchors()[:2])

    assert result["status"] == "unresolved"
    assert result["reason"] == "insufficient_verified_anchors"
    assert result["market_time_verified"] is False


def test_unverified_anchor_is_not_used():
    anchors = _anchors()
    anchors[-1]["verified"] = False
    result = calibrate_video_market_clock(anchors)

    assert result["verified_anchor_count"] == 3
    assert result["status"] == "calibrated"


def test_calibration_rejects_clock_drift_outside_policy():
    result = calibrate_video_market_clock(_anchors(drift_ppm=5_000), max_drift_ppm=1_000)

    assert result["status"] == "rejected"
    assert result["reason"] == "clock_drift_exceeds_limit"


def test_calibration_rejects_duplicate_video_anchor_timestamps():
    anchors = _anchors()
    anchors[1]["video_timestamp_ms"] = anchors[0]["video_timestamp_ms"]

    with pytest.raises(MarketClockCalibrationError, match="duplicate"):
        calibrate_video_market_clock(anchors)


def test_calibration_rejects_timezone_naive_market_anchor():
    anchors = _anchors()
    anchors[0]["market_time_utc"] = "2026-12-12T10:00:00"

    with pytest.raises(MarketClockCalibrationError, match="timezone offset"):
        calibrate_video_market_clock(anchors)


def test_mapping_never_extrapolates_outside_verified_anchor_range():
    calibration = calibrate_video_market_clock(_anchors())

    before = map_video_timestamp_to_market_utc(0, calibration)
    after = map_video_timestamp_to_market_utc(305_001, calibration)

    assert before["status"] == "out_of_calibration_range"
    assert after["status"] == "out_of_calibration_range"
    assert before["market_time_verified"] is False


def test_mapping_rejects_uncalibrated_input():
    result = map_video_timestamp_to_market_utc(
        1_000, {"status": "unresolved", "market_time_verified": False}
    )

    assert result["status"] == "unresolved"
    assert result["reason"] == "clock_not_calibrated"


@pytest.mark.parametrize("timestamp", [True, -1, 1.5])
def test_mapping_rejects_invalid_video_timestamp(timestamp):
    with pytest.raises(MarketClockCalibrationError, match="non-negative integer"):
        map_video_timestamp_to_market_utc(timestamp, {})


def test_market_clock_calibration_rejects_invalid_minimum_anchor_count():
    with pytest.raises(MarketClockCalibrationError, match="at least 3"):
        calibrate_video_market_clock(_anchors(), min_anchors=2)


def test_calibration_rejects_duplicate_evidence_source_ids():
    anchors = _anchors()
    anchors[1]["source_id"] = anchors[0]["source_id"]

    with pytest.raises(MarketClockCalibrationError, match="duplicate source IDs"):
        calibrate_video_market_clock(anchors)


def test_observation_ledger_receives_only_in_range_verified_market_times():
    ledger = {
        "timeline_basis": "video_playback_time",
        "records": [
            {"timestamp_ms": 155_000, "modality": "visual"},
            {"timestamp_ms": 400_000, "modality": "speech"},
        ],
    }

    result = enrich_observation_ledger_with_market_clock(ledger, _anchors())

    assert result["market_time_mapping"] == "calibrated"
    assert result["records"][0]["market_time_status"] == "mapped"
    assert result["records"][0]["market_time_utc"]
    assert result["records"][1]["market_time_status"] == "out_of_calibration_range"
    assert "market_time_utc" not in result["records"][1]


def test_observation_ledger_remains_unresolved_without_verified_anchors():
    ledger = {"records": [{"timestamp_ms": 1000, "modality": "visual"}]}

    result = enrich_observation_ledger_with_market_clock(ledger, [])

    assert result["market_time_mapping"] == "unresolved"
    assert result["records"][0]["market_time_status"] == "unresolved"
    assert "market_time_utc" not in result["records"][0]
