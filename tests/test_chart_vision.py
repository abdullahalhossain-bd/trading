import sys
from types import SimpleNamespace

import pytest

from trading_intelligence.video import chart_vision


def test_extract_chart_fields_normalizes_symbols_and_detects_labels() -> None:
    result = chart_vision._extract_chart_fields(
        "GOLD XAUUSD M15 BUY ENTRY 2345.60 SL 2338.00 TP 2360.00 RSI EMA"
    )

    assert result["symbols"] == ["XAUUSD"]
    assert result["timeframes"] == ["M15"]
    assert result["price_candidates"] == [2345.6, 2338.0, 2360.0]
    assert result["trade_labels"]["buy"] is True
    assert result["trade_labels"]["stop_loss"] is True
    assert result["trade_labels"]["take_profit"] is True
    assert result["indicator_candidates"] == ["RSI", "EMA"]


def test_extract_chart_fields_does_not_invent_missing_values() -> None:
    result = chart_vision._extract_chart_fields("BTCUSD H1 MACD")
    assert result["symbols"] == ["BTCUSD"]
    assert result["timeframes"] == ["H1"]
    assert result["price_candidates"] == []
    assert result["trade_labels"]["sell"] is False


def test_analyze_chart_frame_requires_optional_dependencies(monkeypatch, tmp_path) -> None:
    monkeypatch.setitem(sys.modules, "cv2", None)
    monkeypatch.setitem(sys.modules, "pytesseract", None)

    with pytest.raises(chart_vision.ChartOCRUnavailableError):
        chart_vision.analyze_chart_frame(tmp_path / "frame_000001.jpg")



def test_configure_tesseract_uses_explicit_environment_path(monkeypatch, tmp_path) -> None:
    executable = tmp_path / "tesseract.exe"
    executable.write_bytes(b"test")
    monkeypatch.setenv("TESSERACT_CMD", str(executable))
    monkeypatch.setattr(chart_vision.shutil, "which", lambda _: None)
    fake = SimpleNamespace(pytesseract=SimpleNamespace(tesseract_cmd="tesseract"))

    configured = chart_vision._configure_tesseract(fake)

    assert configured == str(executable)
    assert fake.pytesseract.tesseract_cmd == str(executable)


def test_configure_tesseract_reports_missing_executable(monkeypatch) -> None:
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    monkeypatch.setattr(chart_vision.shutil, "which", lambda _: None)
    monkeypatch.setattr(chart_vision.Path, "is_file", lambda _path: False)
    fake = SimpleNamespace(pytesseract=SimpleNamespace(tesseract_cmd="tesseract"))

    with pytest.raises(chart_vision.ChartOCRUnavailableError, match="TESSERACT_CMD"):
        chart_vision._configure_tesseract(fake)
