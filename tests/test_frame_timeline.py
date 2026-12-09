from __future__ import annotations

import pytest

from trading_intelligence.video.frame_timeline import (
    FrameTimelineError,
    build_estimated_frame_timeline,
    build_frame_timeline,
    load_frame_timestamp,
    load_frame_timestamps,
    parse_ffprobe_frame_pts,
    write_frame_timeline,
)


def test_parse_ffprobe_best_effort_pts_skips_missing_values() -> None:
    assert parse_ffprobe_frame_pts("0.000000\nN/A\n0.040000\n0.080000\n") == [
        0.0,
        0.04,
        0.08,
    ]


def test_parse_ffprobe_rejects_non_monotonic_pts() -> None:
    with pytest.raises(FrameTimelineError, match="non-decreasing"):
        parse_ffprobe_frame_pts("0.0\n0.2\n0.1\n")


def test_build_timeline_maps_samples_to_source_pts() -> None:
    result = build_frame_timeline(
        [0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.50, 0.54],
        fps=2.0,
        frame_count=2,
        filenames=["frame_000001.jpg", "frame_000002.jpg"],
    )

    assert result["timestamp_basis"] == "source_best_effort_presentation_timestamp"
    assert result["records"][0]["timestamp_ms"] == 0
    assert result["records"][1]["timestamp_ms"] == 500
    assert result["mapped_count"] == 2


def test_build_timeline_marks_large_residual_for_review() -> None:
    result = build_frame_timeline([0.0, 0.1, 0.2, 1.6], fps=1.0, frame_count=2)

    assert result["records"][1]["mapping_status"] == "needs_review"
    assert result["review_count"] == 1


@pytest.mark.parametrize(
    ("pts", "fps", "count"),
    [
        ([], 1.0, 1),
        ([0.0, 0.1], 0.0, 1),
        ([0.0, 0.1], 1.0, 0),
        ([0.0, float("nan")], 1.0, 2),
        ([0.1, 0.0], 1.0, 2),
    ],
)
def test_build_timeline_rejects_invalid_inputs(pts, fps, count) -> None:
    with pytest.raises(FrameTimelineError):
        build_frame_timeline(pts, fps=fps, frame_count=count)


def test_playback_timestamps_are_relative_to_nonzero_pts_origin() -> None:
    result = build_frame_timeline(
        [12.5, 12.9, 13.5, 14.0],
        fps=1.0,
        frame_count=2,
    )
    assert result["records"][0]["source_pts_seconds"] == 12.5
    assert result["records"][0]["timestamp_ms"] == 0
    assert result["records"][1]["timestamp_ms"] == 1000


def test_parser_preserves_negative_preroll_pts() -> None:
    assert parse_ffprobe_frame_pts("-0.040000\n0.000000\n") == [-0.04, 0.0]


def test_estimated_timeline_is_explicitly_unavailable_not_verified() -> None:
    result = build_estimated_frame_timeline(
        fps=2.0,
        frame_count=3,
        reason="ffprobe timeout",
    )
    assert result["timestamp_basis"] == "constant_rate_playback_estimate"
    assert result["mapping_coverage"] == 0.0
    assert result["review_count"] == 3
    assert result["records"][2]["timestamp_ms"] == 1000
    assert result["mapping_error"] == "ffprobe timeout"


def test_timeline_sidecar_loaders_keep_only_valid_pts_for_event_clock(tmp_path) -> None:
    timeline = build_frame_timeline(
        [0.0, 0.04, 0.08, 0.50, 0.54, 1.8],
        fps=2.0,
        frame_count=3,
    )
    write_frame_timeline(tmp_path / "frame_timeline.json", timeline)

    assert load_frame_timestamp(tmp_path, 1)["timestamp_ms"] == 0
    assert load_frame_timestamps(tmp_path) == {1: 0, 2: 500}


def test_build_timeline_rejects_boolean_tolerance() -> None:
    with pytest.raises(FrameTimelineError, match="tolerance_ms"):
        build_frame_timeline([0.0, 1.0], fps=1.0, frame_count=1, tolerance_ms=True)


def test_default_pts_tolerance_tracks_source_frame_cadence() -> None:
    result = build_frame_timeline(
        [0.0, 0.033, 0.067, 1.030],
        fps=1.0,
        frame_count=2,
    )
    assert result["records"][1]["mapping_delta_ms"] == 30.0
    assert result["records"][1]["mapping_status"] == "needs_review"
