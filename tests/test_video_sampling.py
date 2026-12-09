import pytest

from trading_intelligence.video.sampling import plan_frame_sampling


def test_sampling_targets_one_fps_for_shorter_videos() -> None:
    result = plan_frame_sampling(120_000)

    assert result["fps"] == 1.0
    assert result["max_frames"] == 5000
    assert result["estimated_frame_count"] == 120
    assert result["timestamp_basis"] == "constant_rate_playback_estimate"


def test_sampling_respects_frame_budget_for_long_videos() -> None:
    result = plan_frame_sampling(7_122_000)

    assert result["fps"] == round(5000 / 7122, 6)
    assert result["estimated_frame_count"] == 5000
    assert result["max_frames"] == 5000
    assert result["source_pts_mapping"] == "not_implemented"


def test_sampling_uses_target_rate_when_duration_is_unknown() -> None:
    result = plan_frame_sampling(None, target_fps=0.5)

    assert result["fps"] == 0.5
    assert result["estimated_frame_count"] == 5000


@pytest.mark.parametrize(
    ("duration_ms", "kwargs", "message"),
    [
        (0, {}, "duration_ms"),
        (-1, {}, "duration_ms"),
        (1000, {"target_fps": 0}, "target_fps"),
        (1000, {"target_fps": 3}, "target_fps"),
        (1000, {"max_frames": 5001}, "max_frames"),
        (1000, {"max_frames": 0}, "max_frames"),
        (600_000_000, {}, "exceeds the supported sampling budget"),
    ],
)
def test_sampling_rejects_invalid_or_unsupported_plans(
    duration_ms: int, kwargs: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        plan_frame_sampling(duration_ms, **kwargs)
