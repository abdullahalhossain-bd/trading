"""Conservative text cleanup and optional trading-term display normalization.

Raw ASR text is never overwritten. Terminology normalization is a display-only
assist for a small, explicit Hindi-to-English trading glossary.
"""

from __future__ import annotations

import re
from typing import Any

_TRADING_TERMS = {
    "गोल्ड": "gold",
    "बुलिश": "bullish",
    "बेरिश": "bearish",
    "बेयरिश": "bearish",
    "रिस्क": "risk",
    "स्कैल्पिंग": "scalping",
    "स्कैलपिंग": "scalping",
    "फेक मूव": "fake move",
    "फेक": "fake",
    "मूव": "move",
    "स्ट्रक्चर मैपिंग": "structure mapping",
    "स्ट्रक्शर मैपिंग": "structure mapping",
    "कैंडल": "candle",
    "चार्ट": "chart",
    "प्राइस": "price",
    "सेल": "sell",
    "बाय": "buy",
    "ट्रेड": "trade",
    "ट्रेडिंग": "trading",
    "स्कैल्प": "scalp",
}


def normalize_trading_terms(text: str) -> str:
    """Normalize only exact glossary phrases; do not infer or rewrite surrounding text."""
    normalized = text
    for source in sorted(_TRADING_TERMS, key=len, reverse=True):
        normalized = re.sub(
            rf"(?<!\w){re.escape(source)}(?!\w)",
            _TRADING_TERMS[source],
            normalized,
        )
    return normalized


def refine_segment_text(text: str, *, trading_terms: bool = False) -> str:
    """Normalize whitespace and controls, optionally normalizing known trading terms."""
    cleaned = "".join(char for char in text if char in "\n\t" or ord(char) >= 32)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return normalize_trading_terms(cleaned) if trading_terms else cleaned


def refine_segments(
    segments: list[dict[str, Any]], *, trading_terms: bool = False
) -> list[dict[str, Any]]:
    """Return copied segments with separate display_text; keep raw ASR text intact."""
    refined = []
    for segment in segments:
        item = dict(segment)
        item["display_text"] = refine_segment_text(
            str(segment.get("text") or ""), trading_terms=trading_terms
        )
        refined.append(item)
    return refined
