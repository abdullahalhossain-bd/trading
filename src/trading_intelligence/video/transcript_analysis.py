import re

# These are recognition hints only. They preserve the original transcript and do
# not infer that a mentioned action was actually executed by the trader.
TERMINOLOGY: dict[str, tuple[str, ...]] = {
    "instrument": (
        r"\bxauusd\b",
        r"\bgold\b",
        r"\bbtcusd\b",
        r"\bbitcoin\b",
        r"\bus\s?oil\b",
        r"\bwti\b",
        r"\bforex\b",
        r"सोना",
        r"गोल्ड",
        r"बिटकॉइन",
    ),
    "trade_direction": (
        r"\bbuy\b",
        r"\bsell\b",
        r"\blong\b",
        r"\bshort\b",
        r"खरीद",
        r"बेच",
        r"लॉन्ग",
        r"शॉर्ट",
    ),
    "entry_exit": (
        r"\bentry\b",
        r"\bexit\b",
        r"\benter\b",
        r"\bclose\s?(?:the\s)?trade\b",
        r"एंट्री",
        r"एग्जिट",
    ),
    "risk_management": (
        r"\bstop\s?loss\b",
        r"\bsl\b",
        r"\btake\s?profit\b",
        r"\btp\b",
        r"\bbreak\s?even\b",
        r"\bbe\b",
        r"\btrailing\s?stop\b",
        r"\brisk\s?reward\b",
        r"\blot\s?size\b",
        r"स्टॉप लॉस",
        r"टेक प्रॉफिट",
    ),
    "market_structure": (
        r"\bswing\s?high\b",
        r"\bswing\s?low\b",
        r"\bhigher\s?high\b",
        r"\bhigher\s?low\b",
        r"\blower\s?high\b",
        r"\blower\s?low\b",
        r"\bbos\b",
        r"\bchoch\b",
        r"\bMSS\b",
        r"\bi[- ]?BOS\b",
        r"\bE[- ]?BOS\b",
        r"\bliquidity\b",
        r"\bliquidity\s+sweep\b",
        r"\bsweep(?:ed|ing)?\b",
        r"\border\s?block\b",
        r"\bOB\b",
        r"\bfair\s?value\s?gap\b",
        r"\bFVG\b",
        r"\binducement\b",
        r"\bIDM\b",
        r"\bdisplacement\b",
        r"\bpremium\b",
        r"\bdiscount\b",
        r"\bequilibrium\b",
        r"\bOTE\b",
        r"\bfibonacci\b",
        r"\bsupport\b",
        r"\bresistance\b",
    ),
    "timeframe": (
        r"\b(?:m1|m5|m15|m30|h1|h4|d1|w1)\b",
        r"\b(?:one|five|fifteen|thirty)\s?(?:minute|minutes)\b",
        r"\b(?:one|four)\s?hour\b",
    ),
    "indicator": (
        r"\brsi\b",
        r"\bmacd\b",
        r"\bema\b",
        r"\bsma\b",
        r"\bvwap\b",
        r"\batr\b",
        r"\bbollinger\b",
    ),
}

COMPILED_TERMINOLOGY = {
    category: tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)
    for category, patterns in TERMINOLOGY.items()
}
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])\d{1,6}(?:[.,]\d{1,6})?(?![A-Za-z])")


def _quality_flag(segment: dict[str, object]) -> str:
    logprob = segment.get("avg_logprob")
    no_speech = segment.get("no_speech_prob")
    if isinstance(logprob, (int, float)) and isinstance(no_speech, (int, float)):
        if logprob < -1.0 or no_speech >= 0.5:
            return "review_required"
        if logprob < -0.6 or no_speech >= 0.25:
            return "low_confidence"
    return "unscored_or_acceptable"


def _build_trade_event_candidates(
    segments: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Group nearby trading mentions into reviewable, non-executable candidates."""
    relevant = {
        "instrument",
        "trade_direction",
        "entry_exit",
        "risk_management",
        "timeframe",
        "market_structure",
    }
    evidence = [
        item
        for item in segments
        if any(match["category"] in relevant for match in item["terminology_candidates"])
        or item["numeric_candidates"]
    ]
    clusters: list[list[dict[str, object]]] = []
    for item in evidence:
        if not clusters:
            clusters.append([item])
            continue
        current = clusters[-1]
        gap_ms = item["start_ms"] - current[-1]["end_ms"]
        span_ms = item["end_ms"] - current[0]["start_ms"]
        if 0 <= gap_ms <= 30_000 and span_ms <= 180_000:
            current.append(item)
        else:
            clusters.append([item])

    candidates: list[dict[str, object]] = []
    for cluster in clusters:
        categories = sorted(
            {
                match["category"]
                for item in cluster
                for match in item["terminology_candidates"]
                if match["category"] in relevant
            }
        )
        if len(categories) < 2:
            continue
        numbers = [
            {
                "segment_index": item["segment_index"],
                "timestamp_ms": item["start_ms"],
                "text": number["text"],
                "role": "unknown_numeric_mention",
            }
            for item in cluster
            for number in item["numeric_candidates"]
        ]
        candidates.append(
            {
                "candidate_id": len(candidates) + 1,
                "start_ms": cluster[0]["start_ms"],
                "end_ms": cluster[-1]["end_ms"],
                "segment_indices": [item["segment_index"] for item in cluster],
                "evidence_categories": categories,
                "evidence_text": [item["original_text"] for item in cluster],
                "numeric_mentions": numbers,
                "status": "possible_trade_discussion_unverified",
                "execution_status": "unknown",
            }
        )
    return candidates


def analyze_transcript(segments: list[dict[str, object]]) -> dict[str, object]:
    """Extract timestamped trading vocabulary candidates without rewriting speech."""
    if not isinstance(segments, list):
        raise ValueError("segments must be a list.")
    if len(segments) > 100000:
        raise ValueError("At most 100000 transcript segments can be analyzed.")

    analyzed: list[dict[str, object]] = []
    category_counts: dict[str, int] = {}
    review_count = 0
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            continue
        text = segment.get("text")
        start_ms = segment.get("start_ms")
        end_ms = segment.get("end_ms")
        if (
            not isinstance(text, str)
            or not text.strip()
            or not isinstance(start_ms, int)
            or not isinstance(end_ms, int)
            or start_ms < 0
            or end_ms < start_ms
        ):
            continue

        matches: list[dict[str, object]] = []
        for category, patterns in COMPILED_TERMINOLOGY.items():
            for pattern in patterns:
                for match in pattern.finditer(text):
                    matches.append(
                        {
                            "category": category,
                            "matched_text": match.group(0),
                            "start_char": match.start(),
                            "end_char": match.end(),
                            "source": "exact_transcript_match",
                        }
                    )
                    category_counts[category] = category_counts.get(category, 0) + 1

        numeric_candidates = [
            {
                "text": match.group(0),
                "start_char": match.start(),
                "end_char": match.end(),
                "role": "unknown_numeric_mention",
            }
            for match in NUMBER_PATTERN.finditer(text)
        ]
        quality = _quality_flag(segment)
        review_count += quality == "review_required"
        analyzed.append(
            {
                "segment_index": index,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "original_text": text,
                "language": segment.get("language"),
                "chunk_index": segment.get("chunk_index"),
                "recognition_quality": quality,
                "terminology_candidates": matches,
                "numeric_candidates": numeric_candidates,
                "interpretation_status": "unverified_transcript_evidence",
            }
        )

    trade_event_candidates = _build_trade_event_candidates(analyzed)

    return {
        "analyzer": "trading_transcript_lexicon_v2",
        "source_preserved": True,
        "segment_count": len(analyzed),
        "review_required_segment_count": review_count,
        "terminology_counts": dict(sorted(category_counts.items())),
        "trade_event_candidate_count": len(trade_event_candidates),
        "trade_event_candidates": trade_event_candidates,
        "segments": analyzed,
        "limitations": [
            "Matched terms are mentions in recognized speech, not verified trade actions.",
            "Numbers are not assigned to price, entry, stop-loss, take-profit, or lot-size roles.",
            "Speech recognition errors and code-switching can cause missed or incorrect matches.",
            "Nearby transcript mentions are grouped heuristically and may combine "
            "unrelated discussion.",
            "A candidate does not prove that an order was placed or a trade was executed.",
            "Visual chart evidence and broker records are required to verify trading events.",
        ],
    }
