import pytest

from trading_intelligence.video.sampling import (
    plan_frame_sampling,
    select_chart_ocr_frame_indices,
)


def test_sampling_targets_one_fps_for_shorter_videos() -> None:
    result = plan_frame_sampling(120_000)
    assert result["fps"] == 1.0
    assert result["max_frames"] == 5000
    assert result["estimated_frame_count"] == 120
    assert result["timestamp_basis"] == "source_pts_pending_post_extraction"


def test_sampling_respects_frame_budget_for_long_videos() -> None:
    result = plan_frame_sampling(7_122_000)
    assert result["fps"] == round(5000 / 7122, 6)
    assert result["estimated_frame_count"] == 5000
    assert result["max_frames"] == 5000
    assert result["source_pts_mapping"] == "ffprobe_best_effort_timestamp_time"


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


def test_chart_ocr_selection_combines_regular_and_event_frames() -> None:
    result = select_chart_ocr_frame_indices(
        100,
        fps=1.0,
        interval_seconds=10,
        event_frame_indices=[4, 55, 101, 0],
    )
    assert result == [1, 4, 11, 21, 31, 41, 51, 55, 61, 71, 81, 91]


def test_chart_ocr_selection_is_bounded_and_deterministic() -> None:
    events = list(range(1, 1001, 2))
    first = select_chart_ocr_frame_indices(
        1000, fps=1.0, event_frame_indices=events, max_frames=50
    )
    second = select_chart_ocr_frame_indices(
        1000, fps=1.0, event_frame_indices=events, max_frames=50
    )
    assert first == second
    assert len(first) <= 50
    assert first == sorted(first)


def test_chart_ocr_selection_handles_empty_and_rejects_invalid_values() -> None:
    assert select_chart_ocr_frame_indices(0, fps=1.0) == []
    with pytest.raises(ValueError, match="fps"):
        select_chart_ocr_frame_indices(10, fps=0)
    with pytest.raises(ValueError, match="frame_count"):
        select_chart_ocr_frame_indices(-1, fps=1.0)


def test_chart_ocr_selection_rejects_boolean_interval() -> None:
    with pytest.raises(ValueError, match="interval_seconds"):
        select_chart_ocr_frame_indices(10, fps=1.0, interval_seconds=True)
