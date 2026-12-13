import os
import re
import shutil
from pathlib import Path
from typing import Any

from trading_intelligence.video.price_axis_calibration import (
    extract_price_axis_calibration,
)


class ChartOCRUnavailableError(RuntimeError):
    """Raised when the optional OCR dependencies or Tesseract binary are unavailable."""


class ChartFrameReadError(RuntimeError):
    """Raised when a chart frame cannot be decoded."""


_SYMBOLS = {
    "GOLD": "XAUUSD",
    "XAUUSD": "XAUUSD",
    "BTCUSD": "BTCUSD",
    "BITCOIN": "BTCUSD",
    "BTC": "BTCUSD",
    "ETHUSD": "ETHUSD",
    "ETHEREUM": "ETHUSD",
    "ETH": "ETHUSD",
    "USOIL": "USOIL",
    "WTI": "USOIL",
    "CRUDE": "USOIL",
    "EURUSD": "EURUSD",
    "GBPUSD": "GBPUSD",
    "USDJPY": "USDJPY",
    "NAS100": "NAS100",
    "USTEC": "NAS100",
    "NDX": "NAS100",
    "SPX500": "SPX500",
    "US500": "SPX500",
    "SP500": "SPX500",
}
_SYMBOL_PATTERN = re.compile(r"\\b(" + "|".join(_SYMBOLS) + r")\\b", re.IGNORECASE)
_TIMEFRAME_PATTERN = re.compile(
    r"\\b(M1|M2|M3|M5|M10|M15|M30|M45|H1|H2|H3|H4|H6|H8|H12|D1|W1|MN1|1M|5M|15M|30M|1H|4H|1D|1W)\\b",
    re.IGNORECASE,
)
_PRICE_PATTERN = re.compile(r"(?<![A-Z])\\d{1,6}[.,]\\d{1,5}(?!\\d)")


def _configure_tesseract(pytesseract: Any) -> str:
    """Resolve and configure the Tesseract executable for this Python process."""
    candidates = [
        os.getenv("TESSERACT_CMD"),
        shutil.which("tesseract"),
        str(
            Path(os.environ.get("ProgramFiles", r"C:\\Program Files"))
            / "Tesseract-OCR"
            / "tesseract.exe"
        ),
        str(
            Path(os.environ.get("ProgramFiles(x86)", r"C:\\Program Files (x86)"))
            / "Tesseract-OCR"
            / "tesseract.exe"
        ),
    ]
    executable = next(
        (
            str(Path(candidate))
            for candidate in candidates
            if candidate and Path(candidate).is_file()
        ),
        None,
    )
    if executable is None:
        raise ChartOCRUnavailableError(
            "Tesseract executable not found. Set TESSERACT_CMD to the full "
            "tesseract.exe path or add Tesseract to PATH."
        )

    pytesseract.pytesseract.tesseract_cmd = executable
    return executable


def _extract_chart_fields(text: str) -> dict[str, Any]:
    normalized = " ".join(text.upper().split())
    symbols = []
    for match in _SYMBOL_PATTERN.finditer(normalized):
        symbol = _SYMBOLS[match.group(1).upper()]
        if symbol not in symbols:
            symbols.append(symbol)

    timeframes = []
    for match in _TIMEFRAME_PATTERN.finditer(normalized):
        timeframe = match.group(1).upper()
        if timeframe not in timeframes:
            timeframes.append(timeframe)

    prices = []
    for match in _PRICE_PATTERN.finditer(normalized):
        value = match.group(0).replace(",", ".")
        try:
            numeric = float(value)
        except ValueError:
            continue
        if numeric not in prices:
            prices.append(numeric)

    labels = {
        "buy": bool(re.search(r"\\bBUY\\b", normalized)),
        "sell": bool(re.search(r"\\bSELL\\b", normalized)),
        "entry": bool(re.search(r"\\bENTRY\\b", normalized)),
        "stop_loss": bool(re.search(r"\\b(SL|STOP\\s*LOSS)\\b", normalized)),
        "take_profit": bool(re.search(r"\\b(TP|TAKE\\s*PROFIT)\\b", normalized)),
        "break_even": bool(re.search(r"\\b(BE|BREAK\\s*EVEN)\\b", normalized)),
    }
    indicators = [
        name
        for name in ("RSI", "MACD", "EMA", "SMA", "VWAP", "BOLLINGER", "ATR", "STOCH")
        if re.search(rf"\\b{name}\\b", normalized)
    ]
    return {
        "symbols": symbols,
        "timeframes": timeframes,
        "price_candidates": prices[:100],
        "trade_labels": labels,
        "indicator_candidates": indicators,
    }


def is_likely_trading_chart(
    gray: Any,
    words: list[dict[str, Any]],
    width: int,
    height: int,
) -> bool:
    """Filter out webcam/talking-head or non-chart frames before Vision LLM calls."""
    import cv2
    import numpy as np

    right_axis_numbers = [
        item
        for item in words
        if item["box"]["left"] >= width * 0.80
        and _PRICE_PATTERN.search(item["text"])
    ]
    if len(right_axis_numbers) >= 3:
        return True

    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)
    return edge_density > 0.015 and len(words) >= 5 and height > 0


def analyze_chart_frame(frame_path: Path) -> dict[str, Any]:
    """OCR a single sampled frame and extract conservative chart-text candidates."""
    try:
        import cv2
        import numpy as np
        import pytesseract
        from pytesseract import Output
    except ImportError as exc:
        raise ChartOCRUnavailableError(
            "Install OCR dependencies with: pip install -e '.[ocr]'"
        ) from exc

    _configure_tesseract(pytesseract)

    image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ChartFrameReadError(f"OpenCV could not decode frame: {frame_path.name}")

    height, width = image.shape[:2]
    if not height or not width:
        raise ChartFrameReadError(f"Frame has invalid dimensions: {frame_path.name}")

    base_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ocr_gray = base_gray
    scale = 2 if max(width, height) < 1800 else 1
    if scale > 1:
        ocr_gray = cv2.resize(
            ocr_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )

    # Invert dark-mode charts to improve OCR against a white background.
    if float(np.mean(ocr_gray)) < 127.0:
        ocr_gray = cv2.bitwise_not(ocr_gray)

    processed = cv2.threshold(
        ocr_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    try:
        data = pytesseract.image_to_data(
            processed,
            output_type=Output.DICT,
            config="--oem 3 --psm 11",
        )
    except Exception as exc:
        raise ChartOCRUnavailableError(
            "Tesseract OCR failed. Verify TESSERACT_CMD and the installed language data."
        ) from exc

    words = []
    for index, raw_text in enumerate(data.get("text", [])):
        word = str(raw_text).strip()
        if not word:
            continue
        try:
            confidence = float(data["conf"][index])
        except (KeyError, IndexError, TypeError, ValueError):
            confidence = -1.0
        if confidence < 0:
            continue
        words.append(
            {
                "text": word,
                "confidence": round(confidence / 100.0, 4),
                "box": {
                    "left": int(data["left"][index]) // scale,
                    "top": int(data["top"][index]) // scale,
                    "width": int(data["width"][index]) // scale,
                    "height": int(data["height"][index]) // scale,
                },
            }
        )

    full_text = " ".join(item["text"] for item in words)
    fields = _extract_chart_fields(full_text)
    confidences = [item["confidence"] for item in words if item["confidence"] >= 0]
    chart_detected = is_likely_trading_chart(
        base_gray, words, int(width), int(height)
    )

    return {
        "frame": frame_path.name,
        "image_width": int(width),
        "image_height": int(height),
        "is_chart_frame": chart_detected,
        "engine": "tesseract",
        "raw_text": full_text,
        "word_count": len(words),
        "mean_word_confidence": (
            round(sum(confidences) / len(confidences), 4) if confidences else None
        ),
        "words": words[:500],
        "fields": fields,
        "price_axis_calibration": extract_price_axis_calibration(
            words,
            image_width=int(width),
            image_height=int(height),
        ),
        "interpretation_status": "unverified_ocr_observation",
    }
