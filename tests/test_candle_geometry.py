from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from trading_intelligence.video.candle_geometry import (  # noqa: E402
    CandleGeometryError,
    _sample_local_background_bgr,
    classify_candle_direction_theme_agnostic,
    extract_candle_geometry,
)


def _chart(path: Path) -> None:
    image = np.full((240, 360, 3), 245, dtype=np.uint8)
    # Low-saturation grid lines should not become candle candidates.
    for y in range(20, 220, 20):
        cv2.line(image, (20, y), (340, y), (210, 210, 210), 1)
    # Green bullish candle: wick plus filled body.
    cv2.line(image, (100, 45), (100, 170), (30, 180, 30), 2)
    cv2.rectangle(image, (94, 90), (106, 140), (30, 180, 30), -1)
    # Red bearish candle: wick plus filled body.
    cv2.line(image, (160, 60), (160, 190), (30, 30, 210), 2)
    cv2.rectangle(image, (154, 85), (166, 150), (30, 30, 210), -1)
    assert cv2.imwrite(str(path), image)


def test_extracts_colored_candle_pixel_geometry(tmp_path) -> None:
    path = tmp_path / "chart.png"
    _chart(path)

    result = extract_candle_geometry(str(path))

    assert result["status"] == "needs_review"
    assert result["coordinate_space"] == "original_image_pixels"
    assert result["interpretation_status"] == "unverified_pixel_geometry"
    assert result["candidate_count"] == 2
    assert result["candles"][0]["direction_candidate"] == "bullish_color_candidate"
    assert result["candles"][1]["direction_candidate"] == "bearish_color_candidate"
    assert result["candles"][0]["high_y"] < result["candles"][0]["low_y"]
    assert result["candles"][0]["body_status"] == "body_candidate"


def test_roi_coordinates_are_returned_in_original_image_space(tmp_path) -> None:
    path = tmp_path / "chart.png"
    _chart(path)

    result = extract_candle_geometry(
        str(path),
        roi={"x": 80, "y": 30, "width": 110, "height": 180},
    )

    assert result["roi"] == {"x": 80, "y": 30, "width": 110, "height": 180}
    assert result["candles"][0]["x_center"] == pytest.approx(100)
    assert result["candles"][0]["high_y"] == 44


def test_rejects_out_of_bounds_roi(tmp_path) -> None:
    path = tmp_path / "chart.png"
    _chart(path)

    with pytest.raises(CandleGeometryError, match="outside"):
        extract_candle_geometry(
            str(path),
            roi={"x": 350, "y": 0, "width": 20, "height": 100},
        )


def test_rejects_invalid_image(tmp_path) -> None:
    path = tmp_path / "invalid.png"
    path.write_bytes(b"not-an-image")

    with pytest.raises(CandleGeometryError, match="decode"):
        extract_candle_geometry(str(path))


def test_detects_blue_candle_as_unknown_direction_on_dark_background(tmp_path) -> None:
    image = np.full((160, 200, 3), 18, dtype=np.uint8)
    cv2.line(image, (100, 25), (100, 130), (220, 100, 25), 3)
    cv2.rectangle(image, (94, 65), (106, 105), (220, 100, 25), -1)
    path = tmp_path / "dark_blue_chart.png"
    assert cv2.imwrite(str(path), image)

    result = extract_candle_geometry(str(path))

    assert result["candidate_count"] == 1
    assert result["candles"][0]["direction_candidate"] == "unknown_color"
    assert result["candles"][0]["status"] == "pixel_geometry_candidate_needs_review"


def test_rejects_boolean_or_non_integer_geometry_thresholds(tmp_path) -> None:
    path = tmp_path / "chart.png"
    _chart(path)

    with pytest.raises(ValueError, match="integers"):
        extract_candle_geometry(str(path), min_height=True)

    with pytest.raises(ValueError, match="integers"):
        extract_candle_geometry(str(path), saturation_threshold=45.5)


def test_rejects_non_integer_roi_coordinates(tmp_path) -> None:
    path = tmp_path / "chart.png"
    _chart(path)

    with pytest.raises(CandleGeometryError, match="integers"):
        extract_candle_geometry(
            str(path),
            roi={"x": 1.5, "y": 0, "width": 100, "height": 100},
        )


def test_detects_monochrome_hollow_candle_on_light_background(tmp_path) -> None:
    image = np.full((180, 220, 3), 245, dtype=np.uint8)
    # Hollow candle outline and wick use neutral dark pixels.
    cv2.line(image, (100, 25), (100, 145), (25, 25, 25), 2)
    cv2.rectangle(image, (93, 65), (107, 110), (25, 25, 25), 2)
    path = tmp_path / "hollow_monochrome.png"
    assert cv2.imwrite(str(path), image)

    result = extract_candle_geometry(str(path))

    assert result["candidate_count"] == 1
    candle = result["candles"][0]
    assert candle["pixel_class"] == "monochrome"
    assert candle["direction_candidate"] == "unknown_color"
    assert candle["body_status"] == "body_candidate"


def test_detects_monochrome_candle_on_dark_background(tmp_path) -> None:
    image = np.full((180, 220, 3), 15, dtype=np.uint8)
    cv2.line(image, (100, 25), (100, 145), (235, 235, 235), 2)
    cv2.rectangle(image, (93, 65), (107, 110), (235, 235, 235), -1)
    path = tmp_path / "dark_monochrome.png"
    assert cv2.imwrite(str(path), image)

    result = extract_candle_geometry(str(path))

    assert result["candidate_count"] == 1
    assert result["candles"][0]["pixel_class"] == "monochrome"
    assert result["candles"][0]["body_status"] == "body_candidate"


def test_classifies_filled_monochrome_dark_and_light_bodies(tmp_path) -> None:
    image = np.full((180, 240, 3), 245, dtype=np.uint8)
    # Dark filled body: bearish candidate.
    cv2.line(image, (80, 20), (80, 150), (45, 45, 45), 2)
    cv2.rectangle(image, (73, 65), (87, 115), (45, 45, 45), -1)
    # Light-gray filled body: bullish candidate, still distinguishable from white.
    cv2.line(image, (160, 25), (160, 145), (225, 225, 225), 2)
    cv2.rectangle(image, (153, 70), (167, 120), (225, 225, 225), -1)
    path = tmp_path / "filled_monochrome.png"
    assert cv2.imwrite(str(path), image)

    result = extract_candle_geometry(str(path))
    directions = [item["direction_candidate"] for item in result["candles"]]
    assert "bearish_monochrome_candidate" in directions
    assert "bullish_monochrome_candidate" in directions



def test_theme_agnostic_direction_classifier_handles_light_and_dark_themes() -> None:
    dark_body = np.full((8, 6, 3), 45, dtype=np.uint8)
    light_body = np.full((8, 6, 3), 225, dtype=np.uint8)
    bright_body = np.full((8, 6, 3), 235, dtype=np.uint8)
    near_background = np.full((8, 6, 3), 244, dtype=np.uint8)

    assert classify_candle_direction_theme_agnostic(dark_body, (245, 245, 245)) == -1
    assert classify_candle_direction_theme_agnostic(light_body, (245, 245, 245)) == 1
    assert classify_candle_direction_theme_agnostic(bright_body, (15, 15, 15)) == 1
    assert classify_candle_direction_theme_agnostic(near_background, (245, 245, 245)) == 0


def test_theme_agnostic_direction_classifier_preserves_other_colors_as_unknown() -> None:
    blue_body = np.full((8, 6, 3), (220, 100, 25), dtype=np.uint8)
    assert classify_candle_direction_theme_agnostic(blue_body, (245, 245, 245)) == 0
    assert classify_candle_direction_theme_agnostic(np.empty((0, 0, 3)), (245, 245, 245)) == 0



def test_local_background_sampling_tracks_gray_risk_reward_overlay() -> None:
    image = np.full((40, 60, 3), 245, dtype=np.uint8)
    # Simulate a gray RR overlay behind the candle and white chart outside it.
    image[10:30, 10:50] = (175, 175, 175)
    image[14:26, 27:33] = (45, 45, 45)

    local_bg = _sample_local_background_bgr(
        image, 27, 32, 14, 25, sample_width=8, fallback_bgr=(245, 245, 245)
    )
    assert local_bg == (175, 175, 175)
    assert classify_candle_direction_theme_agnostic(
        image[14:26, 27:33], local_bg
    ) == -1
