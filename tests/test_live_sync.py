import pytest

from trading_intelligence.video.live_sync import (
    LiveSyncPolicy,
    assess_live_synchronization,
)


def test_live_sync_is_ready_when_all_modalities_are_fresh_and_aligned() -> None:
    result = assess_live_synchronization(
        audio_timestamp_ms=10_000,
        video_timestamp_ms=10_100,
        market_timestamp_ms=10_200,
        observed_at_ms=10_300,
        policy=LiveSyncPolicy(max_staleness_ms=500, max_clock_skew_ms=250),
    )

    assert result.ready is True
    assert result.reason == "synchronized"
    assert result.oldest_age_ms == 300
    assert result.clock_skew_ms == 200


def test_live_sync_fails_closed_when_a_modality_is_missing() -> None:
    result = assess_live_synchronization(
        audio_timestamp_ms=10_000,
        video_timestamp_ms=None,
        market_timestamp_ms=10_100,
        observed_at_ms=10_200,
    )

    assert result.ready is False
    assert result.reason == "missing_modalities:video"


def test_live_sync_rejects_stale_market_data() -> None:
    result = assess_live_synchronization(
        audio_timestamp_ms=10_000,
        video_timestamp_ms=10_050,
        market_timestamp_ms=7_000,
        observed_at_ms=10_100,
        policy=LiveSyncPolicy(max_staleness_ms=1_000, max_clock_skew_ms=500),
    )

    assert result.ready is False
    assert result.reason == "stale_modality_detected"


def test_live_sync_rejects_excessive_clock_skew() -> None:
    result = assess_live_synchronization(
        audio_timestamp_ms=10_000,
        video_timestamp_ms=10_050,
        market_timestamp_ms=9_000,
        observed_at_ms=10_100,
        policy=LiveSyncPolicy(max_staleness_ms=2_000, max_clock_skew_ms=500),
    )

    assert result.ready is False
    assert result.reason == "modality_clock_skew_exceeded"


def test_live_sync_rejects_future_timestamps() -> None:
    result = assess_live_synchronization(
        audio_timestamp_ms=10_000,
        video_timestamp_ms=10_050,
        market_timestamp_ms=10_500,
        observed_at_ms=10_100,
    )

    assert result.ready is False
    assert result.reason == "future_timestamp_detected"


@pytest.mark.parametrize(
    ("max_staleness_ms", "max_clock_skew_ms"),
    [(0, 10), (10, -1), (True, 10), (10, True), (1.5, 10), (10, 1.5)],
)
def test_live_sync_policy_rejects_invalid_limits(
    max_staleness_ms: int, max_clock_skew_ms: int
) -> None:
    with pytest.raises(ValueError):
        LiveSyncPolicy(
            max_staleness_ms=max_staleness_ms,
            max_clock_skew_ms=max_clock_skew_ms,
        )



@pytest.mark.parametrize(
    ("audio_timestamp_ms", "observed_at_ms"),
    [(True, 100), (1.5, 100), (1, False), (1, 100.5)],
)
def test_live_sync_rejects_non_integer_timestamps(
    audio_timestamp_ms, observed_at_ms
) -> None:
    with pytest.raises(ValueError, match="integer"):
        assess_live_synchronization(
            audio_timestamp_ms=audio_timestamp_ms,
            video_timestamp_ms=2,
            market_timestamp_ms=3,
            observed_at_ms=observed_at_ms,
        )
