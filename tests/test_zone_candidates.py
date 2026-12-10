from types import SimpleNamespace

import numpy as np

from trading_intelligence.video.zone_candidates import detect_horizontal_zone_candidates


def _fake_cv2(monkeypatch, lines, *, shape=(240, 240)):
    fake_cv2 = SimpleNamespace(
        IMREAD_GRAYSCALE=0,
        Canny=lambda *_args, **_kwargs: object(),
        HoughLinesP=lambda *_args, **_kwargs: lines,
        imread=lambda *_args, **_kwargs: np.zeros(shape, dtype=np.uint8),
    )
    monkeypatch.setitem(__import__("sys").modules, "cv2", fake_cv2)


def test_detect_horizontal_zone_candidates_groups_repeated_horizontal_lines(monkeypatch, tmp_path):
    lines = np.array(
        [
            [[10, 50, 180, 50]],
            [[15, 52, 175, 52]],
            [[10, 120, 180, 120]],
            [[15, 121, 175, 121]],
            [[20, 190, 100, 195]],
        ],
        dtype=np.int32,
    )
    _fake_cv2(monkeypatch, lines)

    result = detect_horizontal_zone_candidates(tmp_path / "frame.jpg")

    assert result["candidate_count"] == 2
    assert result["probable_gridline_count"] == 0
    assert result["interpretation_status"] == "unverified_cv_candidates"
    assert all(item["status"] == "requires_visual_review" for item in result["candidates"])
    assert all(item["confidence"] <= 0.65 for item in result["candidates"])


def test_regularly_spaced_levels_are_flagged_not_silently_discarded(monkeypatch, tmp_path):
    # Four levels separated by 35 px in the 240 px frame.
    lines = np.array(
        [
            [[10, 35, 180, 35]], [[15, 36, 175, 36]],
            [[10, 70, 180, 70]], [[15, 71, 175, 71]],
            [[10, 105, 180, 105]], [[15, 106, 175, 106]],
            [[10, 140, 180, 140]], [[15, 141, 175, 141]],
        ],
        dtype=np.int32,
    )
    _fake_cv2(monkeypatch, lines)

    result = detect_horizontal_zone_candidates(tmp_path / "frame.jpg")

    assert result["candidate_count"] == 0
    assert result["probable_gridline_count"] == 4
    assert all(
        item["status"] == "probable_gridline_pattern_requires_review"
        for item in result["probable_gridlines"]
    )


def test_detect_horizontal_zone_candidates_returns_empty_for_gridless_frame(monkeypatch, tmp_path):
    _fake_cv2(monkeypatch, None)

    result = detect_horizontal_zone_candidates(tmp_path / "frame.jpg")

    assert result["candidate_count"] == 0
    assert result["probable_gridline_count"] == 0
    assert result["status"] == "no_candidates"



def test_sparse_dashed_horizontal_runs_are_not_promoted_to_candidates(
    monkeypatch, tmp_path
):
    lines = np.array(
        [
            [[10, 50, 25, 50]],
            [[50, 50, 65, 50]],
            [[90, 50, 105, 50]],
            [[10, 52, 25, 52]],
            [[50, 52, 65, 52]],
            [[90, 52, 105, 52]],
        ],
        dtype=np.int32,
    )
    _fake_cv2(monkeypatch, lines)

    result = detect_horizontal_zone_candidates(tmp_path / "frame.jpg")

    assert result["candidate_count"] == 0
    assert result["dashed_like_group_count"] == 1
