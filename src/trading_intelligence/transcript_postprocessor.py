"""
Transcript Intelligence Post-Processor & Structured Rule Extractor
Designed for Trading Intelligence Platform (free/local, zero paid APIs).

Features:
1. Trading terminology auto-correction (fixes common ASR errors
   for BOS, i-BOS, MSS, CHoCH, FVG, OB, etc.)
2. Symbol & timeframe normalization
3. Structured trading intent & rule extraction (Setup, Action, Entry, SL, TP, Missing-field flags)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

# Common ASR mishearings -> canonical trading terms
TERMINOLOGY_CORRECTIONS: dict[str, str] = {
    r"\b(?:b\.?\s*o\.?\s*s\.?|bee oh ess|boss break)\b": "BOS",
    r"\b(?:i[\s\-]?b\.?\s*o\.?\s*s\.?|eye boss|internal boss)\b": "i-BOS",
    r"\b(?:m\.?\s*s\.?\s*s\.?|em ess ess|market structure shift)\b": "MSS",
    r"\b(?:c\.?\s*h\.?\s*o\.?\s*c\.?\s*h\.?|chock|chalk|change of character)\b": "CHoCH",
    r"\b(?:f\.?\s*v\.?\s*g\.?|ef vee gee|fair value gap)\b": "FVG",
    r"\b(?:i\.?\s*f\.?\s*v\.?\s*g\.?|inversion fvg)\b": "IFVG",
    r"\b(?:o\.?\s*b\.?|order block)\b": "OB",
    r"\b(?:i\.?\s*d\.?\s*m\.?|inducement)\b": "IDM",
    r"\b(?:s\.?\s*l\.?|stop loss|stoploss)\b": "SL",
    r"\b(?:t\.?\s*p\.?|take profit|target price)\b": "TP",
    r"\b(?:xau\s*usd|gold usd|xau/usd)\b": "XAUUSD",
    r"\b(?:eur\s*usd|euro usd|eur/usd)\b": "EURUSD",
    r"\b(?:btc\s*usd|bitcoin usd|btc/usd)\b": "BTCUSD",
    r"\b(?:us\s*oil|wti oil)\b": "USOIL",
}

TIMEFRAME_PATTERNS: list[tuple[str, str]] = [
    (r"\b(\d+)\s*(?:min|mins|minute|minutes|m)\b", r"\1m"),
    (r"\b(\d+)\s*(?:hr|hrs|hour|hours|h)\b", r"\1h"),
    (r"\b(?:daily|1\s*day|d1)\b", "1D"),
    (r"\b(?:weekly|1\s*week|w1)\b", "1W"),
]

SETUP_KEYWORDS: list[str] = [
    "i-BOS",
    "BOS",
    "MSS",
    "CHoCH",
    "IFVG",
    "FVG",
    "OB",
    "IDM",
    "liquidity sweep",
    "breakout",
    "resistance",
    "support",
]


@dataclass(frozen=True)
class TranscriptSegment:
    start_sec: float
    end_sec: float
    text: str


@dataclass(frozen=True)
class StructuredTradeRule:
    start_sec: float
    end_sec: float
    normalized_text: str
    symbol: str | None
    timeframe: str | None
    action: Literal["BUY", "SELL", "WAIT", "EXIT", "UNKNOWN"]
    setups: list[str]
    entry_price: float | None
    stop_loss: float | None
    take_profit: float | None
    flags: list[str] = field(default_factory=list)


def normalize_transcript_text(text: str) -> str:
    """Normalize ASR transcript text with canonical trading terms and timeframes."""
    cleaned = " ".join(text.strip().split())

    for pattern, replacement in TERMINOLOGY_CORRECTIONS.items():
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)

    for pattern, replacement in TIMEFRAME_PATTERNS:
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)

    return cleaned


def _extract_action(text: str) -> Literal["BUY", "SELL", "WAIT", "EXIT", "UNKNOWN"]:
    lower = text.lower()
    if re.search(r"\b(exit|close trade|close position|বের হয়ে)\b", lower):
        return "EXIT"
    if re.search(r"\b(wait|hold|অপেক্ষা|no trade)\b", lower) and not re.search(
        r"\b(buy|sell|long|short)\b", lower
    ):
        return "WAIT"
    if re.search(r"\b(buy|long|বাই)\b", lower):
        return "BUY"
    if re.search(r"\b(sell|short|সেল)\b", lower):
        return "SELL"
    return "UNKNOWN"


def _extract_price_after_keyword(text: str, keywords: tuple[str, ...]) -> float | None:
    joined = "|".join(re.escape(k) for k in keywords)
    match = re.search(
        rf"(?:{joined})\s*(?:at|around|near|above|below|is|:|=)?\s*(\d+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return float(match.group(1))
    return None


def extract_trade_rule(segment: TranscriptSegment) -> StructuredTradeRule:
    """Convert a raw transcript segment into a structured, verifiable trading rule."""
    norm = normalize_transcript_text(segment.text)

    symbol_match = re.search(r"\b(XAUUSD|EURUSD|BTCUSD|USOIL|GBPUSD|USDJPY)\b", norm)
    symbol = symbol_match.group(1) if symbol_match else None

    tf_match = re.search(r"\b(\d+[mh]|1D|1W)\b", norm)
    timeframe = tf_match.group(1) if tf_match else None

    action = _extract_action(norm)
    setups = [
        kw for kw in SETUP_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", norm, flags=re.IGNORECASE)
    ]

    entry_price = _extract_price_after_keyword(norm, ("entry", "break", "above", "below", "at"))
    stop_loss = _extract_price_after_keyword(norm, ("SL", "stop loss"))
    take_profit = _extract_price_after_keyword(norm, ("TP", "take profit", "target"))

    flags: list[str] = []
    if action in ("BUY", "SELL"):
        if stop_loss is None:
            flags.append("missing_sl")
        if entry_price is None:
            flags.append("missing_entry_price")
    if symbol is None:
        flags.append("missing_symbol")

    return StructuredTradeRule(
        start_sec=segment.start_sec,
        end_sec=segment.end_sec,
        normalized_text=norm,
        symbol=symbol,
        timeframe=timeframe,
        action=action,
        setups=setups,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        flags=flags,
    )


def process_transcript(segments: list[TranscriptSegment]) -> list[StructuredTradeRule]:
    """Process a list of transcript segments into structured trading rules."""
    return [extract_trade_rule(seg) for seg in segments]
