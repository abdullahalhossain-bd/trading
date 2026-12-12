from __future__ import annotations  # isort: skip_file

from typing import Any

from trading_intelligence.candlestick_patterns import detect_candlestick_patterns
from trading_intelligence.market_structure import analyze_market_structure
from trading_intelligence.market_structure_mapping import build_market_structure_map


DETECTOR_VERSION = "unified_ohlc_evidence_v1"


def analyze_unified_market(
    candles: list[dict[str, Any]],
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
    left_bars: int = 2,
    right_bars: int = 2,
    equal_tolerance_price: float = 0.0,
    min_fvg_gap_price: float = 0.0,
    liquidity_sweep_buffer_price: float = 0.0,
    displacement_atr_period: int = 14,
    displacement_atr_multiplier: float = 1.5,
    displacement_min_body_ratio: float = 0.65,
    displacement_close_location_threshold: float = 0.75,
    inducement_max_bars: int = 20,
) -> dict[str, Any]:
    """Combine independent OHLC detectors into one timestamped evidence response."""
    structure = analyze_market_structure(
        candles,
        left_bars=left_bars,
        right_bars=right_bars,
        equal_tolerance_price=equal_tolerance_price,
        min_fvg_gap_price=min_fvg_gap_price,
        liquidity_sweep_buffer_price=liquidity_sweep_buffer_price,
        displacement_atr_period=displacement_atr_period,
        displacement_atr_multiplier=displacement_atr_multiplier,
        displacement_min_body_ratio=displacement_min_body_ratio,
        displacement_close_location_threshold=displacement_close_location_threshold,
        inducement_max_bars=inducement_max_bars,
    )
    structure_map = build_market_structure_map(
        candles, structure["pivots"], structure["structure_breaks"]
    )
    patterns = detect_candlestick_patterns(candles)
    timeline: list[dict[str, Any]] = []

    def add(
        event_type: str,
        index: int | None,
        timestamp: str | None,
        details: dict[str, Any],
    ) -> None:
        if index is None or timestamp is None:
            return
        timeline.append(
            {
                "event_type": event_type,
                "index": index,
                "timestamp": timestamp,
                "details": details,
                "interpretation_status": "ohlc_derived_unverified",
            }
        )

    for pivot in structure["pivots"]:
        add(
            "confirmed_swing_pivot",
            pivot["confirmed_at_index"],
            pivot["confirmation_timestamp"],
            {
                "pivot_type": pivot["pivot_type"],
                "label": pivot["label"],
                "price": pivot["price"],
                "pivot_index": pivot["pivot_index"],
                "pivot_timestamp": pivot["pivot_timestamp"],
                "confirmation_delay_bars": pivot["confirmation_delay_bars"],
            },
        )
    for event in structure["structure_breaks"]:
        add(
            event["event_type"],
            event["break_index"],
            event["break_timestamp"],
            event,
        )
    for event in structure["fair_value_gaps"]:
        add(
            "fair_value_gap_formed",
            event["formation_index"],
            event["formation_timestamp"],
            event,
        )
    for event in structure["order_blocks"]:
        add("order_block_candidate", event["break_index"], event["break_timestamp"], event)
    for event in structure["liquidity_pools"]:
        add(
            "liquidity_pool_confirmed",
            event["confirmation_index"],
            event["confirmation_timestamp"],
            event,
        )
    for event in structure["liquidity_sweeps"]:
        add("liquidity_sweep", event["sweep_index"], event["sweep_timestamp"], event)
    for event in structure["displacement_candles"]:
        add("displacement_candidate", event["index"], event["timestamp"], event)
    for event in structure["inducement_sequences"]:
        add(
            "inducement_sequence_candidate",
            event["structure_break_index"],
            event["structure_break_timestamp"],
            event,
        )
    for event in patterns["patterns"]:
        add(
            "candlestick_pattern",
            event["index"],
            event["timestamp"],
            {
                "pattern": event["pattern"],
                "direction": event["direction"],
                "rule": event["rule"],
                "body_ratio": event["body_ratio"],
                "status": event["status"],
            },
        )

    timeline.sort(key=lambda item: (item["index"], item["event_type"]))
    summary = {
        "candle_count": len(candles),
        "structure_bias": structure["summary"]["structure_bias"],
        "pivot_count": len(structure["pivots"]),
        "structure_break_count": len(structure["structure_breaks"]),
        "fair_value_gap_count": len(structure["fair_value_gaps"]),
        "order_block_count": len(structure["order_blocks"]),
        "liquidity_pool_count": len(structure["liquidity_pools"]),
        "liquidity_sweep_count": len(structure["liquidity_sweeps"]),
        "displacement_count": len(structure["displacement_candles"]),
        "inducement_sequence_count": len(structure["inducement_sequences"]),
        "candlestick_pattern_count": len(patterns["patterns"]),
        "timeline_event_count": len(timeline),
    }
    return {
        "detector": DETECTOR_VERSION,
        "symbol": symbol,
        "timeframe": timeframe,
        "source": "supplied_ohlc",
        "source_preserved": True,
        "lookahead_used": False,
        "as_of_timestamp": candles[-1]["timestamp"],
        "summary": summary,
        "evidence_timeline": timeline,
        "market_structure": structure,
        "market_structure_map": structure_map,
        "candlestick_patterns": patterns,
        "status": "analysis_only_no_trade_signal",
        "interpretation_status": "ohlc_derived_unverified",
        "limitations": [
            (
                "All evidence is derived from supplied OHLC candles and is not independently "
                "verified market data."
            ),
            "Pivots enter the timeline at confirmation time, not at the earlier extreme timestamp.",
            (
                "FVG, order-block and liquidity status fields describe the full supplied history "
                "as of the last candle; they are not known at formation time."
            ),
            (
                "Chart-image OCR and visual candle geometry are intentionally excluded and must "
                "remain separate evidence sources."
            ),
            (
                "This endpoint does not generate entries, exits, position sizes, probabilities "
                "or execution instructions."
            ),
        ],
    }
