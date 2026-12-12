"""Fail-closed freshness and clock-skew checks for synchronized live analysis."""

from dataclasses import asdict, dataclass
from typing import Literal

Modality = Literal["audio", "video", "market"]


@dataclass(frozen=True)
class LiveSyncPolicy:
    """Limits for timestamps normalized to the same UTC/monotonic millisecond clock."""

    max_staleness_ms: int = 2_000
    max_clock_skew_ms: int = 750

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_staleness_ms, bool)
            or not isinstance(self.max_staleness_ms, int)
            or self.max_staleness_ms < 1
        ):
            raise ValueError("max_staleness_ms must be a positive integer.")
        if (
            isinstance(self.max_clock_skew_ms, bool)
            or not isinstance(self.max_clock_skew_ms, int)
            or self.max_clock_skew_ms < 0
        ):
            raise ValueError("max_clock_skew_ms must be a non-negative integer.")


@dataclass(frozen=True)
class LiveSyncAssessment:
    ready: bool
    reason: str
    observed_at_ms: int
    latest_timestamps_ms: dict[str, int | None]
    oldest_age_ms: int | None
    clock_skew_ms: int | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def assess_live_synchronization(
    *,
    audio_timestamp_ms: int | None,
    video_timestamp_ms: int | None,
    market_timestamp_ms: int | None,
    observed_at_ms: int,
    policy: LiveSyncPolicy = LiveSyncPolicy(),
) -> LiveSyncAssessment:
    """Fail closed unless all modalities are present, fresh, and on one clock domain.

    The caller must normalize all timestamps to UTC epoch milliseconds or the
    same monotonic session clock before calling this function. Media-relative
    PTS values must never be compared directly with wall-clock market timestamps.
    """
    timestamps: dict[str, int | None] = {
        "audio": audio_timestamp_ms,
        "video": video_timestamp_ms,
        "market": market_timestamp_ms,
    }
    if isinstance(observed_at_ms, bool) or not isinstance(observed_at_ms, int):
        raise ValueError("observed_at_ms must be an integer.")
    if observed_at_ms < 0:
        raise ValueError("observed_at_ms must be non-negative.")
    if any(
        value is not None
        and (isinstance(value, bool) or not isinstance(value, int))
        for value in timestamps.values()
    ):
        raise ValueError("modality timestamps must be integers.")
    if any(value is not None and value < 0 for value in timestamps.values()):
        raise ValueError("modality timestamps must be non-negative.")

    missing = [name for name, value in timestamps.items() if value is None]
    if missing:
        return LiveSyncAssessment(
            ready=False,
            reason=f"missing_modalities:{','.join(missing)}",
            observed_at_ms=observed_at_ms,
            latest_timestamps_ms=timestamps,
            oldest_age_ms=None,
            clock_skew_ms=None,
        )

    present = [int(value) for value in timestamps.values() if value is not None]
    ages = [observed_at_ms - value for value in present]
    if any(age < 0 for age in ages):
        return LiveSyncAssessment(
            ready=False,
            reason="future_timestamp_detected",
            observed_at_ms=observed_at_ms,
            latest_timestamps_ms=timestamps,
            oldest_age_ms=max(ages),
            clock_skew_ms=max(present) - min(present),
        )

    oldest_age = max(ages)
    skew = max(present) - min(present)
    if oldest_age > policy.max_staleness_ms:
        reason = "stale_modality_detected"
        ready = False
    elif skew > policy.max_clock_skew_ms:
        reason = "modality_clock_skew_exceeded"
        ready = False
    else:
        reason = "synchronized"
        ready = True

    return LiveSyncAssessment(
        ready=ready,
        reason=reason,
        observed_at_ms=observed_at_ms,
        latest_timestamps_ms=timestamps,
        oldest_age_ms=oldest_age,
        clock_skew_ms=skew,
    )
