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
    assert "price_candidates" not in result
    assert result["line_candidates"]
    assert all("price" not in line for line in result["line_candidates"])


def test_chart_structure_rejects_unreadable_frame(tmp_path) -> None:
    pytest.importorskip("cv2")
    from trading_intelligence.video.chart_structure import ChartStructureFrameError

    with pytest.raises(ChartStructureFrameError):
        analyze_chart_structure(tmp_path / "missing.jpg")
