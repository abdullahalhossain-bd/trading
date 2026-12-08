from pathlib import Path
from typing import Any


class OpenCVUnavailableError(RuntimeError):
    """Raised when the optional OpenCV package is not installed."""


class FrameReadError(RuntimeError):
    """Raised when OpenCV cannot decode a frame."""


def inspect_frame(frame_path: Path) -> dict[str, Any]:
    """Return basic visual-quality metadata for a decoded frame."""
    try:
        import cv2
    except ImportError as exc:
        raise OpenCVUnavailableError(
            "OpenCV is optional. Install it with: pip install -e '.[video]'"
        ) from exc

    frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise FrameReadError(f"OpenCV could not decode frame: {frame_path.name}")

    height, width = frame.shape[:2]
    channels = frame.shape[2] if len(frame.shape) > 2 else 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    return {
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "aspect_ratio": round(width / height, 6) if height else None,
        "mean_brightness": round(brightness, 4),
        "laplacian_variance": round(sharpness, 4),
    }
