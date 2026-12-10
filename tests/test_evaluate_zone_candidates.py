from pathlib import Path

import scripts.evaluate_zone_candidates as evaluator


def test_discover_frames_is_sorted_and_filters_non_images(tmp_path):
    (tmp_path / "frame_2.JPG").write_bytes(b"")
    (tmp_path / "frame_1.png").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "frame_3.webp").write_bytes(b"")

    frames = evaluator.discover_frames(tmp_path)

    assert [path.name for path in frames] == ["frame_1.png", "frame_2.JPG"]


def test_discover_frames_can_scan_recursively(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "frame_1.png").write_bytes(b"")

    frames = evaluator.discover_frames(tmp_path, recursive=True)

    assert [path.relative_to(tmp_path).as_posix() for path in frames] == [
        "nested/frame_1.png"
    ]


def test_evaluate_frames_aggregates_detector_output_and_keeps_errors(tmp_path, monkeypatch):
    (tmp_path / "good.png").write_bytes(b"")
    (tmp_path / "bad.png").write_bytes(b"")

    def fake_detector(path: Path):
        if path.name == "bad.png":
            raise ValueError("unreadable frame")
        return {
            "status": "candidates_found",
            "candidate_count": 2,
            "candidates": [{"center_y_px": 123}],
            "probable_gridline_count": 1,
            "probable_gridlines": [{"center_y_px": 80}],
            "probable_overlay_count": 3,
            "probable_overlays": [{}, {}, {}],
            "dashed_like_group_count": 4,
            "detector": "test-detector",
            "interpretation_status": "unverified_cv_candidates",
        }

    monkeypatch.setattr(evaluator, "detect_horizontal_zone_candidates", fake_detector)

    report = evaluator.evaluate_frames(tmp_path)

    assert report["evaluation_mode"] == "detector_only_existing_frames"
    assert report["frame_count"] == 2
    assert report["totals"] == {
        "candidate_count": 2,
        "probable_gridline_count": 1,
        "probable_overlay_count": 3,
        "dashed_like_group_count": 4,
        "error_count": 1,
    }
    assert report["detectors"] == ["test-detector"]
    assert report["frames"][0]["frame"] == "bad.png"
    assert report["frames"][0]["status"] == "error"
    assert report["frames"][1]["candidates"] == [{"center_y_px": 123}]
    assert "does not classify" in report["safety_notice"]


def test_discover_frames_rejects_missing_directory(tmp_path):
    missing = tmp_path / "missing"

    try:
        evaluator.discover_frames(missing)
    except NotADirectoryError as exc:
        assert "does not exist" in str(exc)
    else:
        raise AssertionError("Expected missing frame directory to fail")
