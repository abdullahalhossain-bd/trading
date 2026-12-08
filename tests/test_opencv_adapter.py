import sys
from types import SimpleNamespace

import pytest

from trading_intelligence.video import opencv


class FakeGray:
    def mean(self) -> float:
        return 127.5


class FakeFrame:
    shape = (720, 1280, 3)


def test_inspect_frame_returns_visual_quality_metadata(monkeypatch, tmp_path) -> None:
    fake_cv2 = SimpleNamespace(
        IMREAD_COLOR=1,
        COLOR_BGR2GRAY=2,
        CV_64F=3,
        imread=lambda *_args: FakeFrame(),
        cvtColor=lambda *_args: FakeGray(),
        Laplacian=lambda *_args: SimpleNamespace(var=lambda: 42.25),
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    result = opencv.inspect_frame(tmp_path / "frame.jpg")

    assert result["width"] == 1280
    assert result["height"] == 720
    assert result["channels"] == 3
    assert result["mean_brightness"] == 127.5
    assert result["laplacian_variance"] == 42.25


def test_inspect_frame_rejects_undecodable_image(monkeypatch, tmp_path) -> None:
    fake_cv2 = SimpleNamespace(IMREAD_COLOR=1, imread=lambda *_args: None)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    with pytest.raises(opencv.FrameReadError):
        opencv.inspect_frame(tmp_path / "broken.jpg")
