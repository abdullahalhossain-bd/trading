"""Optional PaddleOCR 3 adapter for chart-text benchmarking.

The adapter is deliberately isolated from the default Tesseract path. It does
not install PaddlePaddle, download models, or alter application behavior unless
the user explicitly enables this provider.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class PaddleOCRUnavailableError(RuntimeError):
    """Raised when the optional PaddleOCR runtime is unavailable."""


class PaddleOCRAdapter:
    """Lazy, CPU-first PaddleOCR adapter returning normalized word observations."""

    def __init__(self, *, language: str = "en", use_gpu: bool = False) -> None:
        if use_gpu:
            raise ValueError("This initial adapter is CPU-only; GPU support is not enabled.")
        self.language = language
        self._engine: Any | None = None

    def _get_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise PaddleOCRUnavailableError(
                "PaddleOCR is optional. Follow docs/CHART_VISION_HARDENING.md "
                "to install the compatible CPU runtime."
            ) from exc

        try:
            self._engine = PaddleOCR(
                lang=self.language,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                device="cpu",
            )
        except Exception as exc:
            raise PaddleOCRUnavailableError(
                f"PaddleOCR initialization failed: {type(exc).__name__}: {exc}"
            ) from exc
        return self._engine

    def recognize(self, image_path: Path) -> dict[str, Any]:
        """Run OCR and preserve text, score and original-image bounding boxes."""
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        engine = self._get_engine()
        try:
            raw_results = engine.predict(str(image_path))
            observations = self._normalize_results(raw_results)
        except PaddleOCRUnavailableError:
            raise
        except Exception as exc:
            raise PaddleOCRUnavailableError(
                f"PaddleOCR inference failed: {type(exc).__name__}: {exc}"
            ) from exc

        confidences = [item["confidence"] for item in observations]
        return {
            "engine": "paddleocr",
            "model_family": "PaddleOCR-3",
            "image": image_path.name,
            "word_count": len(observations),
            "mean_word_confidence": (
                round(sum(confidences) / len(confidences), 4) if confidences else None
            ),
            "words": observations[:1000],
            "interpretation_status": "unverified_ocr_observation",
        }

    @staticmethod
    def _normalize_results(raw_results: Any) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        if raw_results is None:
            return normalized

        for result in raw_results:
            payload = getattr(result, "json", None)
            if callable(payload):
                payload = payload()
            if not isinstance(payload, dict):
                payload = getattr(result, "res", None)
            if not isinstance(payload, dict):
                continue

            # PaddleOCR 3 prediction JSON commonly nests fields under "res".
            data = payload.get("res", payload)
            if not isinstance(data, dict):
                continue

            texts = data.get("rec_texts") or []
            scores = data.get("rec_scores") or []
            boxes = data.get("rec_boxes") or data.get("dt_polys") or []
            for index, text in enumerate(texts):
                value = str(text).strip()
                if not value:
                    continue
                try:
                    score = float(scores[index])
                except (IndexError, TypeError, ValueError):
                    score = 0.0
                box: list[list[float]] = []
                try:
                    raw_box = boxes[index]
                    if hasattr(raw_box, "tolist"):
                        raw_box = raw_box.tolist()
                    if raw_box and isinstance(raw_box[0], (int, float)):
                        # rec_boxes is [x_min, y_min, x_max, y_max].
                        x1, y1, x2, y2 = (float(item) for item in raw_box[:4])
                        box = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                    else:
                        box = [
                            [float(point[0]), float(point[1])] for point in raw_box
                        ]
                except (IndexError, TypeError, ValueError):
                    box = []
                normalized.append(
                    {
                        "text": value,
                        "confidence": max(0.0, min(1.0, score)),
                        "box": box,
                    }
                )
        return normalized
