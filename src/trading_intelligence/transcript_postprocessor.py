"""
Transcript Intelligence Post-Processor & Structured Rule Extractor.
Research-only extraction: normalized text and inferred fields must be verified
against the original audio/video and market data before any trading use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

TERMINOLOGY_CORRECTIONS: dict[str, str] = {
    r"\b(?:b\.?\s*o\.?\s*s\.?|bee oh ess|boss break)\b": "BOS",
    r"\b(?:i[\s-]?b\.?\s*o\.?\s*s\.?|eye boss|internal boss)\b": "i-BOS",
    r"\b(?:m\.?\s*s\.?\s*s\.?|em ess ess|market structure shift)\b": "MSS",
    r"\b(?:c\.?\s*h\.?\s*o\.?\s*c\.?\s*h\.?|chock|chalk|change of character)\b": "CHoCH",
    r"\b(?:f\.?\s*v\.?\s*g\.?|ef vee gee|fair value gap)\b": "FVG",
    r"\b(?:i\.?\s*f\.?\s*v\.?\s*g\.?|inversion fvg)\b": "IFVG",
    r"\b(?:o\.?\s*b\.?|order block)\b": "OB",
    r"\b(?:i\.?\s*d\.?\s*m\.?|inducement)\b": "IDM",
    r"\b(?:s\.?\s*l\.?|stop loss|stoploss)\b": "SL",
    r"\b(?:t\.?\s*p\.?|take profit|target price)\b": "TP",
    r"\b(?:xau\s*usd|gold usd|xau/usd|gold|sona)\b": "XAUUSD",
    r"\b(?:eur\s*usd|euro usd|eur/usd)\b": "EURUSD",
    r"\b(?:btc\s*usd|bitcoin usd|btc/usd)\b": "BTCUSD",
    r"\b(?:us\s*oil|wti oil|crude oil)\b": "USOIL",
    r"(?<!\w)(?:स्टॉप\s*लॉस|स्टॉपलॉस)(?!\w)": "SL",
    r"(?<!\w)(?:टेक\s*प्रॉफिट|टारगेट)(?!\w)": "TP",
    r"(?<!\w)सोना(?!\w)": "XAUUSD",
    r"(?<!\w)(?:স্টপ\s*লস|স্টপলস)(?!\w)": "SL",
    r"(?<!\w)(?:টেক\s*প্রফিট|টার্গেট)(?!\w)": "TP",
    r"(?<!\w)সোনা(?!\w)": "XAUUSD",
}

TIMEFRAME_PATTERNS: list[tuple[str, str]] = [
    (r"\b(\d+)\s*(?:min|mins|minute|minutes|m)\b", r"\1m"),
    (r"\b(\d+)\s*(?:hr|hrs|hour|hours|h)\b", r"\1h"),
    (r"\b(?:daily|1\s*day|d1)\b", "1D"),
    (r"\b(?:weekly|1\s*week|w1)\b", "1W"),
]

SETUP_KEYWORDS: list[str] = [
    "liquidity sweep", "resistance", "breakout", "support",
    "i-BOS", "CHoCH", "IFVG", "BOS", "MSS", "FVG", "OB", "IDM",
]

_NEGATION_ACTION_PATTERN = re.compile(
    r"(?:\b(?:don't|do not|never|avoid|no|mat)\s+(?:buy|sell|long|short|enter)\b"
    r"|\b(?:nahi|nahin)\s+(?:kharid|khareed|bech|buy|sell)\b"
    r"|(?<!\w)(?:কিনবেন\s*না|কিনো\s*না|বাই\s*করো\s*না|সেল\s*করো\s*না)(?!\w))",
    re.IGNORECASE,
)
_CONDITIONAL_PATTERN = re.compile(
    r"\b(?:if|agar|when|once|unless|jab)\b|(?<!\w)(?:যদি|যখন)(?!\w)",
    re.IGNORECASE,
)
_BEHAVIOR_PATTERNS: dict[str, str] = {
    "fomo": r"\b(?:fomo|missed the move|chasing|jaldi entry|chhut gaya)\b",
    "revenge_trading": r"\b(?:revenge|recover loss|wapas lena|loss cover)\b",
    "patience_discipline": (
        r"\b(?:wait for confirmation|patience|intezaar|sabar|follow rule|discipline)\b"
        r"|(?<!\w)অপেক্ষা(?!\w)"
    ),
    "loss_reflection": (
        r"\b(?:my mistake|wrong entry|galti|nuksan|bad trade|should have waited)\b"
        r"|(?<!\w)(?:লোকসান|ভুল)(?!\w)"
    ),
    "fear_hesitation": r"\b(?:scared|fear|hesitat|dar lag)\b|(?<!\w)ভয়(?!\w)",
    "overtrading": r"\b(?:overtrad|too many trades|bar bar trade)\b|(?<!\w)বারবার\s*ট্রেড(?!\w)",
}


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
    condition_type: Literal["direct", "conditional", "negated"] = "direct"
    behavior_cues: list[str] = field(default_factory=list)


def normalize_transcript_text(text: str) -> str:
    """Normalize common ASR variants without changing the source transcript."""
    cleaned = " ".join(text.strip().split())
    for pattern, replacement in TERMINOLOGY_CORRECTIONS.items():
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
    for pattern, replacement in TIMEFRAME_PATTERNS:
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
    return cleaned


def _extract_action(
    text: str,
) -> tuple[
    Literal["BUY", "SELL", "WAIT", "EXIT", "UNKNOWN"],
    Literal["direct", "conditional", "negated"],
]:
    lower = text.casefold()
    condition_type: Literal["direct", "conditional", "negated"] = (
        "conditional" if _CONDITIONAL_PATTERN.search(lower) else "direct"
    )
    negation = _NEGATION_ACTION_PATTERN.search(lower)
    if negation:
        buy_matches = list(
            re.finditer(
                r"\b(?:buy|long|kharid|khareed)\b|(?<!\w)(?:বাই|खरीद)(?!\w)",
                lower,
                flags=re.IGNORECASE,
            )
        )
        sell_matches = list(
            re.finditer(
                r"\b(?:sell|short|bech)\b|(?<!\w)(?:সেল|बेच)(?!\w)",
                lower,
                flags=re.IGNORECASE,
            )
        )
        later_actions = [
            (match.start(), "BUY")
            for match in buy_matches
            if match.start() > negation.end()
        ] + [
            (match.start(), "SELL")
            for match in sell_matches
            if match.start() > negation.end()
        ]
        if later_actions:
            _, action = max(later_actions)
            return action, "negated"
        return "WAIT", "negated"
    if re.search(
        r"\b(?:exit|close trade|close position|nikal jao)\b"
        r"|(?<!\w)(?:বের\s*হও|বের\s*হয়ে\s*যাও)(?!\w)",
        lower,
    ):
        return "EXIT", condition_type
    if re.search(
        r"\b(?:wait|hold|no trade|intezaar)\b|(?<!\w)(?:অপেক্ষা|থাকো)(?!\w)",
        lower,
    ) and not re.search(
        r"\b(?:buy|sell|long|short|kharid|bech)\b|(?<!\w)(?:বাই|সেল)(?!\w)",
        lower,
    ):
        return "WAIT", condition_type
    if re.search(r"\b(?:buy|long|kharid|khareed)\b|(?<!\S)(?:বাই|खरीद)(?!\S)", lower):
        return "BUY", condition_type
    if re.search(r"\b(?:sell|short|bech)\b|(?<!\S)(?:সেল|बेच)(?!\S)", lower):
        return "SELL", condition_type
    return "UNKNOWN", condition_type


def _extract_price_after_keyword(text: str, keywords: tuple[str, ...]) -> float | None:
    joined = "|".join(re.escape(k) for k in keywords)
    match = re.search(
        rf"(?:{joined})\s*(?:at|around|near|above|below|is|:|=)?\s*(\d[\d,]*(?:\.\d+)?)(?!\s*(?:%|m\b|h\b|am\b|pm\b))",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def _extract_setups(norm: str) -> list[str]:
    masked = norm
    found: list[str] = []
    for keyword in sorted(SETUP_KEYWORDS, key=len, reverse=True):
        pattern = re.compile(rf"(?<!\w){re.escape(keyword)}(?!\w)", re.IGNORECASE)
        if pattern.search(masked):
            found.append(keyword)
            masked = pattern.sub(" ", masked)
    return found


def _extract_behavior_cues(norm: str) -> list[str]:
    return [
        cue for cue, pattern in _BEHAVIOR_PATTERNS.items()
        if re.search(pattern, norm, flags=re.IGNORECASE)
    ]


def extract_trade_rule(
    segment: TranscriptSegment,
    *,
    inherited_symbol: str | None = None,
    inherited_timeframe: str | None = None,
) -> StructuredTradeRule:
    """Extract a tentative rule; inherited context is bounded by process_transcript."""
    norm = normalize_transcript_text(segment.text)
    symbol_match = re.search(r"\b(XAUUSD|EURUSD|BTCUSD|USOIL|GBPUSD|USDJPY)\b", norm, re.IGNORECASE)
    symbol = symbol_match.group(1).upper() if symbol_match else inherited_symbol
    tf_match = re.search(r"\b(\d+[mh]|1D|1W)\b", norm, re.IGNORECASE)
    timeframe = tf_match.group(1) if tf_match else inherited_timeframe

    action, condition_type = _extract_action(norm)
    setups = _extract_setups(norm)
    behavior_cues = _extract_behavior_cues(norm)
    entry_price = _extract_price_after_keyword(norm, ("entry", "entry price"))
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
    if condition_type == "conditional":
        flags.append("conditional_rule_requires_trigger_verification")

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
        condition_type=condition_type,
        behavior_cues=behavior_cues,
    )


def process_transcript(
    segments: list[TranscriptSegment],
    *,
    context_carry_seconds: float = 25.0,
) -> list[StructuredTradeRule]:
    """Process segments in source order; carry symbol/timeframe only across short gaps."""
    if context_carry_seconds < 0:
        raise ValueError("context_carry_seconds must be non-negative.")
    rules: list[StructuredTradeRule] = []
    last_symbol: str | None = None
    last_timeframe: str | None = None
    last_end_sec: float | None = None

    for segment in segments:
        gap_sec = (
            segment.start_sec - last_end_sec
            if last_end_sec is not None
            else None
        )
        can_inherit = (
            gap_sec is not None
            and -context_carry_seconds <= gap_sec <= context_carry_seconds
        )
        rule = extract_trade_rule(
            segment,
            inherited_symbol=last_symbol if can_inherit else None,
            inherited_timeframe=last_timeframe if can_inherit else None,
        )
        rules.append(rule)
        if rule.symbol is not None:
            last_symbol = rule.symbol
        if rule.timeframe is not None:
            last_timeframe = rule.timeframe
        last_end_sec = segment.end_sec
    return rules
