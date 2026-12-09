from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from trading_intelligence.video.chart_image_quality import (  # noqa: E402
    ChartImageReadError,
    prepare_chart_image,
)
from trading_intelligence.video.chart_region_detection import (  # noqa: E402
    ChartRegionDetectionError,
    crop_chart_region,
    detect_chart_regions,
)


def _synthetic_chart(path: Path) -> None:
    image = np.full((480, 800, 3), 245, dtype=np.uint8)
    cv2.rectangle(image, (80, 40), (730, 420), (30, 30, 30), 2)
    for y in range(100, 400, 50):
        cv2.line(image, (80, y), (730, y), (180, 180, 180), 1)
    for x in range(120, 700, 35):
        cv2.line(image, (x, 180), (x, 250), (20, 120, 20), 3)
        cv2.rectangle(image, (x - 5, 195), (x + 5, 230), (20, 120, 20), -1)
    assert cv2.imwrite(str(path), image)


def test_chart_image_quality_returns_preprocessing_variants(tmp_path) -> None:
    image_path = tmp_path / "synthetic.png"
    _synthetic_chart(image_path)

    result = prepare_chart_image(str(image_path))

    assert result["width"] == 800
    assert result["height"] == 480
    assert result["quality_flag"] in {
        "usable",
        "low_sharpness",
        "low_contrast",
        "extreme_brightness",
    }
    assert set(result["variants"]) == {
        "grayscale",
        "clahe",
        "adaptive_threshold",
        "otsu_threshold",
    }
    assert result["coordinate_space"] == "original_image_pixels"


def test_chart_region_detector_returns_reviewable_candidates(tmp_path) -> None:
    image_path = tmp_path / "synthetic.png"
    _synthetic_chart(image_path)

    result = detect_chart_regions(str(image_path))

    assert result["detector"] == "opencv_line_geometry_candidate_v2"
    assert result["image_width"] == 800
    assert result["image_height"] == 480
    assert result["status"] in {"needs_review", "no_region_candidate"}
    assert result["candidate_count"] == len(result["regions"])


def test_chart_image_quality_rejects_invalid_image(tmp_path) -> None:
    image_path = tmp_path / "invalid.png"
    image_path.write_bytes(b"not-an-image")
    with pytest.raises(ChartImageReadError):
        prepare_chart_image(str(image_path))


def test_chart_region_detector_rejects_invalid_image(tmp_path) -> None:
    image_path = tmp_path / "invalid.png"
    image_path.write_bytes(b"not-an-image")
    with pytest.raises(ChartRegionDetectionError):
        detect_chart_regions(str(image_path))



def test_chart_region_detector_rejects_full_frame_candidate(tmp_path) -> None:
    image_path = tmp_path / "full_frame.png"
    image = np.full((480, 800, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (799, 479), (0, 0, 0), 3)
    for y in range(20, 460, 20):
        cv2.line(image, (5, y), (795, y), (0, 0, 0), 1)
    assert cv2.imwrite(str(image_path), image)

    result = detect_chart_regions(str(image_path))

    assert result["status"] == "no_region_candidate"
    assert result["candidate_count"] == 0


def test_crop_chart_region_writes_padded_crop_and_coordinates(tmp_path) -> None:
    image_path = tmp_path / "source.png"
    output_path = tmp_path / "crops" / "roi.png"
    _synthetic_chart(image_path)

    result = crop_chart_region(
        str(image_path),
        {"x": 100, "y": 80, "width": 200, "height": 120},
        str(output_path),
        padding=10,
    )

    crop = cv2.imread(str(output_path))
    assert crop is not None
    assert crop.shape[:2] == (140, 220)
    assert result["x"] == 90
    assert result["y"] == 70
    assert result["width"] == 220
    assert result["height"] == 140
    assert result["coordinate_space"] == "original_image_pixels"


def test_crop_chart_region_rejects_out_of_bounds_region(tmp_path) -> None:
    image_path = tmp_path / "source.png"
    _synthetic_chart(image_path)

    with pytest.raises(ChartRegionDetectionError):
        crop_chart_region(
            str(image_path),
            {"x": 900, "y": 10, "width": 50, "height": 50},
            str(tmp_path / "outside.png"),
        )
