from types import SimpleNamespace

import numpy as np

from trading_intelligence.video.zone_candidates import detect_horizontal_zone_candidates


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
    fake_cv2 = SimpleNamespace(
        IMREAD_GRAYSCALE=0,
        Canny=lambda *_args, **_kwargs: object(),
        HoughLinesP=lambda *_args, **_kwargs: lines,
        imread=lambda *_args, **_kwargs: np.zeros((240, 240), dtype=np.uint8),
    )
    monkeypatch.setitem(__import__("sys").modules, "cv2", fake_cv2)

    result = detect_horizontal_zone_candidates(tmp_path / "frame.jpg")

    assert result["candidate_count"] == 2
    assert result["interpretation_status"] == "unverified_cv_candidates"
    assert all(item["status"] == "requires_visual_review" for item in result["candidates"])
    assert all(item["confidence"] <= 0.65 for item in result["candidates"])


def test_detect_horizontal_zone_candidates_returns_empty_for_gridless_frame(monkeypatch, tmp_path):
    fake_cv2 = SimpleNamespace(
        IMREAD_GRAYSCALE=0,
        Canny=lambda *_args, **_kwargs: object(),
        HoughLinesP=lambda *_args, **_kwargs: None,
        imread=lambda *_args, **_kwargs: np.zeros((240, 240), dtype=np.uint8),
    )
    monkeypatch.setitem(__import__("sys").modules, "cv2", fake_cv2)

    result = detect_horizontal_zone_candidates(tmp_path / "frame.jpg")

    assert result["candidate_count"] == 0
    assert result["status"] == "no_candidates"
