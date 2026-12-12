import pytest

from trading_intelligence.video.chart_structure import analyze_chart_structure


def test_chart_structure_returns_pixel_candidates_without_price_claims(tmp_path) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    image = np.zeros((240, 400, 3), dtype=np.uint8)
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
    assert all(
        item["geometry_quality"] in {"medium_heuristic", "low_heuristic"} for item in geometry
    )
    assert all(item["body"]["fill_ratio"] > 0 for item in geometry)
    assert any(
        item["upper_wick"]["length_px"] > 0
        and item["lower_wick"]["length_px"] > 0
        and item["separation_status"] == "body_and_connected_wick_candidates"
        for item in geometry
    )
    assert "price_candidates" not in result
    assert result["line_candidates"]
    assert all("price" not in line for line in result["line_candidates"])


def test_hollow_candle_body_keeps_its_vertical_outline_separate_from_wicks(tmp_path) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    image = np.zeros((240, 400, 3), dtype=np.uint8)
    color = (0, 220, 0)
    cv2.rectangle(image, (120, 90), (130, 125), color, 1)
    cv2.line(image, (125, 65), (125, 90), color, 2)
    cv2.line(image, (125, 125), (125, 155), color, 2)
    frame = tmp_path / "hollow_chart.png"
    assert cv2.imwrite(str(frame), image)

    result = analyze_chart_structure(frame)
    geometry = result["candle_geometry_candidates"]
    assert len(geometry) == 1
    candle = geometry[0]
    assert candle["body"]["height"] >= 30
    assert candle["body"]["style_candidate"] == "hollow_or_outline_body_candidate"
    assert candle["body"]["row_coverage"] >= 0.75
    assert candle["upper_wick"]["length_px"] >= 20
    assert candle["lower_wick"]["length_px"] >= 25
    assert candle["geometry_quality"] == "medium_heuristic"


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
