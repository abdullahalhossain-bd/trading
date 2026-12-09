"""Chart-frame quality metrics and preprocessing variants for OCR benchmarking."""

from __future__ import annotations

from typing import Any


class ChartImageProcessingUnavailableError(RuntimeError):
    """Raised when the optional OpenCV runtime is unavailable."""


class ChartImageReadError(ValueError):
    """Raised when an image cannot be decoded or has invalid dimensions."""


def prepare_chart_image(image_path: str) -> dict[str, Any]:
    """Return quality metrics and OCR-friendly image variants.

    Variants are in-memory NumPy arrays and are not persisted. The caller can
    benchmark OCR against the original grayscale, CLAHE, and adaptive-threshold
    variants without losing the source frame or its coordinate system.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ChartImageProcessingUnavailableError(
            "Install OpenCV with: pip install -e '.[video]'"
        ) from exc

    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ChartImageReadError(f"OpenCV could not decode image: {image_path}")

    height, width = image.shape[:2]
    if height < 32 or width < 32:
        raise ChartImageReadError("Chart image must be at least 32x32 pixels.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_for_metrics = gray
    if max(width, height) < 1600:
        gray_for_metrics = cv2.resize(
            gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC
        )

    sharpness = float(cv2.Laplacian(gray_for_metrics, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())
    edges = cv2.Canny(gray, 60, 160)
    edge_density = float(cv2.countNonZero(edges) / (width * height))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    adaptive = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    otsu = cv2.threshold(
        enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    if sharpness < 35:
        quality = "low_sharpness"
    elif contrast < 20:
        quality = "low_contrast"
    elif brightness < 35 or brightness > 225:
        quality = "extreme_brightness"
    else:
        quality = "usable"

    return {
        "width": int(width),
        "height": int(height),
        "mean_brightness": round(brightness, 3),
        "contrast_stddev": round(contrast, 3),
        "laplacian_variance": round(sharpness, 3),
        "edge_density": round(edge_density, 5),
        "quality_flag": quality,
        "variants": {
            "grayscale": gray,
            "clahe": enhanced,
            "adaptive_threshold": adaptive,
            "otsu_threshold": otsu,
        },
        "coordinate_space": "original_image_pixels",
    }
