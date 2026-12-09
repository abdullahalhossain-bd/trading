from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from trading_intelligence.video.candle_geometry import (  # noqa: E402
    CandleGeometryError,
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
    assert result["candles"][0]["high_y"] == 45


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
