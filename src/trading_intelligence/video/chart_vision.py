import re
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
    "USOIL": "USOIL",
    "WTI": "USOIL",
}
_SYMBOL_PATTERN = re.compile(r"\b(" + "|".join(_SYMBOLS) + r")\b", re.IGNORECASE)
_TIMEFRAME_PATTERN = re.compile(r"\b(M1|M5|M15|M30|H1|H4|D1|W1)\b", re.IGNORECASE)
_PRICE_PATTERN = re.compile(r"(?<![A-Z])\d{1,6}[.,]\d{1,5}(?!\d)")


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
        "buy": bool(re.search(r"\bBUY\b", normalized)),
        "sell": bool(re.search(r"\bSELL\b", normalized)),
        "entry": bool(re.search(r"\bENTRY\b", normalized)),
        "stop_loss": bool(re.search(r"\b(SL|STOP\s*LOSS)\b", normalized)),
        "take_profit": bool(re.search(r"\b(TP|TAKE\s*PROFIT)\b", normalized)),
        "break_even": bool(re.search(r"\b(BE|BREAK\s*EVEN)\b", normalized)),
    }
    indicators = [
        name
        for name in ("RSI", "MACD", "EMA", "SMA", "VWAP", "BOLLINGER", "ATR", "STOCH")
        if re.search(rf"\b{name}\b", normalized)
    ]
    return {
        "symbols": symbols,
        "timeframes": timeframes,
        "price_candidates": prices[:100],
        "trade_labels": labels,
        "indicator_candidates": indicators,
    }


def analyze_chart_frame(frame_path: Path) -> dict[str, Any]:
    """OCR a single sampled frame and extract conservative chart-text candidates.

    Returned values are OCR observations only. They are not verified market data,
    chart structure, or trade instructions.
    """
    try:
        import cv2
        import pytesseract
        from pytesseract import Output
    except ImportError as exc:
        raise ChartOCRUnavailableError(
            "Install OCR dependencies with: pip install -e '.[ocr]'"
        ) from exc

    image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ChartFrameReadError(f"OpenCV could not decode frame: {frame_path.name}")

    height, width = image.shape[:2]
    if not height or not width:
        raise ChartFrameReadError(f"Frame has invalid dimensions: {frame_path.name}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = 2 if max(width, height) < 1800 else 1
    if scale > 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    processed = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    try:
        data = pytesseract.image_to_data(
            processed,
            output_type=Output.DICT,
            config="--oem 3 --psm 11",
        )
    except Exception as exc:
        raise ChartOCRUnavailableError(
            "Tesseract OCR failed. Install the Tesseract executable and add it to PATH."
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
    return {
        "frame": frame_path.name,
        "image_width": int(width),
        "image_height": int(height),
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
