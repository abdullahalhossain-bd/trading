from pathlib import Path
from types import SimpleNamespace

import pytest

from trading_intelligence.video.paddle_ocr import (
    PaddleOCRAdapter,
    PaddleOCRUnavailableError,
)


def test_paddle_ocr_adapter_normalizes_v3_prediction(monkeypatch, tmp_path) -> None:
    image = tmp_path / "chart.png"
    image.write_bytes(b"test-image")

    class FakeEngine:
        def predict(self, _path):
            return [
                SimpleNamespace(
                    json={
                        "res": {
                            "rec_texts": ["XAUUSD", "M15"],
                            "rec_scores": [0.98, 0.91],
                            "rec_boxes": [[10, 20, 80, 40], [90, 20, 120, 40]],
                        }
                    }
                )
            ]

    class FakePaddleOCR:
        def __init__(self, **kwargs):
            assert kwargs["device"] == "cpu"
            self.kwargs = kwargs

        def predict(self, path):
            return FakeEngine().predict(path)

    monkeypatch.setitem(
        __import__("sys").modules,
        "paddleocr",
        SimpleNamespace(PaddleOCR=FakePaddleOCR),
    )

    result = PaddleOCRAdapter().recognize(image)

    assert result["engine"] == "paddleocr"
    assert result["word_count"] == 2
    assert result["words"][0]["text"] == "XAUUSD"
    assert result["words"][0]["confidence"] == pytest.approx(0.98)
    assert result["words"][0]["box"] == [
        [10.0, 20.0],
        [80.0, 20.0],
        [80.0, 40.0],
        [10.0, 40.0],
    ]


def test_paddle_ocr_adapter_rejects_missing_image(tmp_path) -> None:
    adapter = PaddleOCRAdapter()
    with pytest.raises(FileNotFoundError):
        adapter.recognize(Path(tmp_path / "missing.png"))


def test_paddle_ocr_adapter_is_cpu_only() -> None:
    with pytest.raises(ValueError, match="CPU-only"):
        PaddleOCRAdapter(use_gpu=True)


def test_paddle_ocr_adapter_reports_missing_optional_runtime(monkeypatch, tmp_path) -> None:
    image = tmp_path / "chart.png"
    image.write_bytes(b"test-image")
    monkeypatch.setitem(__import__("sys").modules, "paddleocr", None)

    with pytest.raises(PaddleOCRUnavailableError, match="optional"):
        PaddleOCRAdapter().recognize(image)
