import pytest

from trading_intelligence.video.chart_structure import analyze_chart_structure


def test_chart_structure_returns_pixel_candidates_without_price_claims(tmp_path) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    image = np.zeros((240, 400, 3), dtype=np.uint8)
    # BGR green/red candle-like bodies plus wick-like strokes.
    cv2.rectangle(image, (100, 80), (108, 130), (0, 220, 0), -1)
    cv2.line(image, (104, 65), (104, 150), (0, 220, 0), 2)
    cv2.rectangle(image, (160, 100), (168, 155), (0, 0, 220), -1)
    cv2.line(image, (164, 85), (164, 175), (0, 0, 220), 2)
    cv2.line(image, (30, 190), (370, 190), (255, 255, 255), 2)
    frame = tmp_path / "chart.jpg"
    assert cv2.imwrite(str(frame), image)

    result = analyze_chart_structure(frame)
    assert result["counts"]["color_components"] >= 2
    assert result["counts"]["bullish_color_components"] >= 1
    assert result["counts"]["bearish_color_components"] >= 1
    assert result["interpretation_status"] == "unverified_pixel_geometry"
    assert result["counts"]["candle_geometry_candidates"] >= 2
    geometry = result["candle_geometry_candidates"]
    assert all(item["geometry_quality"] == "medium_heuristic" for item in geometry)
    assert all(item["validation_status"] == "passed_heuristic_filters" for item in geometry)
    assert all(item["body"]["fill_ratio"] > 0 for item in geometry)
    for item in geometry:
        metrics = item["shape_metrics"]
        assert metrics["full_range_height_px"] >= item["body"]["height"]
        assert 0 < metrics["body_to_range_ratio"] <= 1
        assert 0 <= metrics["upper_wick_ratio"] <= 1
        assert 0 <= metrics["lower_wick_ratio"] <= 1
        assert 0 <= metrics["total_wick_ratio"] <= 1
        assert 0 < metrics["body_fill_ratio"] <= 1
    assert any(
        item["upper_wick"]["length_px"] > 0
        and item["lower_wick"]["length_px"] > 0
        and item["separation_status"] == "body_and_connected_wick_candidates"
        for item in geometry
    )
    assert "price_candidates" not in result
    assert result["line_candidates"]
    assert all("price" not in line for line in result["line_candidates"])


def test_chart_structure_rejects_unreadable_frame(tmp_path) -> None:
    pytest.importorskip("cv2")
    from trading_intelligence.video.chart_structure import ChartStructureFrameError

    with pytest.raises(ChartStructureFrameError):
        analyze_chart_structure(tmp_path / "missing.jpg")


def test_chart_region_requires_multiple_gridline_rows(tmp_path) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    image = np.zeros((240, 400, 3), dtype=np.uint8)
    for y in (40, 90, 140, 190):
        cv2.line(image, (35, y), (365, y), (90, 90, 90), 1)
    cv2.rectangle(image, (100, 80), (108, 130), (0, 220, 0), -1)
    cv2.line(image, (104, 65), (104, 150), (0, 220, 0), 2)
    frame = tmp_path / "grid_chart.jpg"
    assert cv2.imwrite(str(frame), image)

    result = analyze_chart_structure(frame)
    region = result["chart_region_candidate"]
    assert region is not None
    assert region["supporting_gridline_rows"] >= 3
    assert region["interpretation_status"] == "unverified_chart_region_candidate"
    assert result["candle_search_scope"] == "chart_region_candidate"
    assert region["bbox"]["x"] >= 0
    assert region["bbox"]["x"] + region["bbox"]["width"] <= 400


def test_single_horizontal_line_is_not_a_chart_region(tmp_path) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    image = np.zeros((240, 400, 3), dtype=np.uint8)
    cv2.line(image, (30, 190), (370, 190), (255, 255, 255), 2)
    frame = tmp_path / "single_line.jpg"
    assert cv2.imwrite(str(frame), image)

    result = analyze_chart_structure(frame)
    assert result["chart_region_candidate"] is None
    assert result["candle_search_scope"] == "full_frame_fallback"


def test_chart_structure_rejects_flat_colored_overlay_as_candle(tmp_path) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    image = np.zeros((240, 400, 3), dtype=np.uint8)
    # A short, wide colored overlay can form a connected component but is not
    # plausible candle-body geometry under the conservative shape filters.
    cv2.rectangle(image, (120, 100), (150, 105), (0, 220, 0), -1)
    frame = tmp_path / "flat_overlay.jpg"
    assert cv2.imwrite(str(frame), image)

    result = analyze_chart_structure(frame)
    assert result["counts"]["color_components"] >= 1
    assert result["counts"]["candle_geometry_candidates"] == 0
    assert result["counts"]["candle_geometry_rejected"] >= 1
    rejected = result["candle_geometry_rejected_candidates"]
    assert any(
        "body_width_exceeds_candle_limit" in item["rejection_reasons"]
        or "body_shape_too_flat_for_candle" in item["rejection_reasons"]
        for item in rejected
    )
    assert result["interpretation_status"] == "unverified_pixel_geometry"



def test_chart_structure_preserves_hollow_body_as_low_quality_candidate(tmp_path) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    image = np.zeros((240, 400, 3), dtype=np.uint8)
    # Unfilled candle body with separate upper/lower wick strokes.
    cv2.rectangle(image, (120, 80), (128, 115), (0, 220, 0), 2)
    cv2.line(image, (124, 55), (124, 80), (0, 220, 0), 2)
    cv2.line(image, (124, 115), (124, 145), (0, 220, 0), 2)
    frame = tmp_path / "hollow_candle.png"
    assert cv2.imwrite(str(frame), image)

    result = analyze_chart_structure(frame)
    hollow = [
        item
        for item in result["candle_geometry_candidates"]
        if item["body"]["style_candidate"] == "hollow_outline_candidate"
    ]
    assert hollow
    assert hollow[0]["geometry_quality"] == "low_heuristic"
    assert hollow[0]["validation_status"] == "accepted_low_quality_review"
    assert hollow[0]["body"]["component_fill_ratio"] < 0.45
    assert result["interpretation_status"] == "unverified_pixel_geometry"


def test_chart_structure_preserves_small_doji_like_body_for_review(tmp_path) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    image = np.zeros((240, 400, 3), dtype=np.uint8)
    cv2.rectangle(image, (150, 100), (158, 101), (0, 0, 220), -1)
    cv2.line(image, (154, 75), (154, 100), (0, 0, 220), 2)
    cv2.line(image, (154, 101), (154, 130), (0, 0, 220), 2)
    frame = tmp_path / "small_body.png"
    assert cv2.imwrite(str(frame), image)

    result = analyze_chart_structure(frame)
    small_bodies = [
        item
        for item in result["candle_geometry_candidates"]
        if item["body"]["style_candidate"] == "small_body_candidate"
    ]
    assert small_bodies
    assert small_bodies[0]["body"]["height"] < 3
    assert small_bodies[0]["geometry_quality"] == "low_heuristic"
    assert small_bodies[0]["validation_status"] == "accepted_low_quality_review"
    assert result["interpretation_status"] == "unverified_pixel_geometry"


def test_chart_structure_keeps_separated_adjacent_same_color_candles_distinct(
    tmp_path,
) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    image = np.zeros((240, 400, 3), dtype=np.uint8)
    for x, top, bottom in ((120, 70, 120), (140, 90, 145)):
        cv2.rectangle(image, (x, top), (x + 7, bottom), (0, 220, 0), -1)
        cv2.line(image, (x + 3, top - 15), (x + 3, top), (0, 220, 0), 2)
        cv2.line(image, (x + 3, bottom), (x + 3, bottom + 15), (0, 220, 0), 2)
    frame = tmp_path / "adjacent_candles.png"
    assert cv2.imwrite(str(frame), image)

    result = analyze_chart_structure(frame)
    assert result["counts"]["candle_geometry_candidates"] == 2
    centers = [
        item["body"]["x"] + item["body"]["width"] / 2
        for item in result["candle_geometry_candidates"]
    ]
    assert centers == sorted(centers)
