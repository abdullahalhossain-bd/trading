"""Evidence-first orchestration for video-derived trading knowledge.

This module deliberately stops short of backtesting and closed-loop rule promotion:
the repository currently has no OHLC strategy bridge or auto-learning implementation.
It records research candidates in the existing append-only StrategyRegistry instead.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from trading_intelligence.ifvg_and_bpr import (
    detect_balanced_price_ranges,
    detect_fvgs,
    detect_inversion_fvgs,
)
from trading_intelligence.inducement_detector import detect_inducement
from trading_intelligence.learning.trader_thinking_engine import (
    extract_decision_observations,
    reconstruct_decision_profile,
)
from trading_intelligence.learning.trader_behavioral_playbook import (
    TraderBehavioralPlaybook,
    TranscriptTurn,
    extract_behavioral_playbook,
    merge_playbooks,
)
from trading_intelligence.learning.trader_thinking_engine import (
    extract_decision_observations,
    reconstruct_decision_profile,
)
from trading_intelligence.power_of_three_amd import detect_po3_amd
from trading_intelligence.protected_levels import analyze_protected_levels
from trading_intelligence.strategy_registry import StrategyRegistry
from trading_intelligence.time_based_liquidity import detect_time_based_liquidity
from trading_intelligence.transcript_postprocessor import (
    TranscriptSegment,
    process_transcript,
)
from trading_intelligence.video.structure_reconciliation import (
    StructureEventRef,
    reconcile_frame_with_market_structure,
)


def run_full_video_learning_pipeline(
    *,
    video_id: int,
    speaker_id: str,
    symbol: str,
    timeframe: str,
    transcript_segments: list[dict[str, Any]],
    market_candles: list[dict[str, Any]],
    frame_events: list[dict[str, Any]] | None = None,
    existing_playbook: TraderBehavioralPlaybook | None = None,
    registry: StrategyRegistry | None = None,
    strategy_version: int = 1,
    output_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run transcript learning, OHLC analysis, reconciliation and registry capture.

    Candle data must be independently sourced and timestamped OHLC. Frame events
    are visual annotations, not ground truth. No broker execution is performed.
    """
    if not isinstance(market_candles, list) or not market_candles:
        raise ValueError("market_candles must be a non-empty verified OHLC list")
    segments = [TranscriptSegment(**item) for item in transcript_segments]
    rules = process_transcript(segments)
    turns = [TranscriptTurn(**item) for item in transcript_segments]
    decision_observations = extract_decision_observations(
        trader_id=speaker_id,
        video_id=video_id,
        market=symbol,
        timeframe=timeframe,
        turns=turns,
    )
    decision_profile = (
        reconstruct_decision_profile(decision_observations)
        if decision_observations
        else {
            "trader_id": speaker_id,
            "status": "insufficient_explicit_decision_evidence",
            "live_execution_enabled": False,
        }
    )
    extracted_playbook = extract_behavioral_playbook(
        speaker_id=speaker_id, video_id=video_id, turns=turns
    )
    playbook = (
        merge_playbooks(existing_playbook, extracted_playbook)
        if existing_playbook is not None
        else extracted_playbook
    )
    decision_observations = extract_decision_observations(
        trader_id=speaker_id,
        video_id=video_id,
        market=symbol,
        timeframe=timeframe,
        turns=turns,
    )
    decision_profile = (
        reconstruct_decision_profile(decision_observations)
        if decision_observations
        else None
    )

    protected = analyze_protected_levels(market_candles)
    inducements = detect_inducement(market_candles)
    fvgs = detect_fvgs(market_candles)
    ifvgs = detect_inversion_fvgs(market_candles, fvgs)
    bprs = detect_balanced_price_ranges(fvgs)
    time_liquidity = detect_time_based_liquidity(market_candles)
    po3 = detect_po3_amd(market_candles)

    reports = []
    bos_events = protected["bos_events"]

    def _event_level(event: dict[str, Any]) -> float:
        level = event.get("broken_swing_high") or event.get("broken_swing_low") or 0.0
        return float(level)

    for frame in frame_events or []:
        video_event = StructureEventRef(
            event_type=str(frame["event_type"]),
            direction=str(frame["direction"]).upper(),
            level=float(frame["level"]),
            confirmed_by_close=bool(frame.get("confirmed_by_close", True)),
        )
        matching = next(
            (
                event
                for event in bos_events
                if (
                    ("BULLISH" if "BULLISH" in event["direction"] else "BEARISH")
                    == video_event.direction
                    and abs(_event_level(event) - video_event.level)
                    <= max(abs(video_event.level) * 0.0015, 1e-9)
                )
            ),
            None,
        )
        code_event = None
        if matching is not None:
            level = matching.get("broken_swing_high") or matching.get("broken_swing_low")
            code_event = StructureEventRef(
                event_type="BOS",
                direction=video_event.direction,
                level=float(level),
                confirmed_by_close=True,
            )
        reports.append(
            reconcile_frame_with_market_structure(
                video_id=video_id,
                frame_index=int(frame.get("frame_index", 1)),
                symbol=symbol,
                timeframe=timeframe,
                video_event=video_event,
                our_event=code_event,
            )
        )

    strategy_key = f"{speaker_id}_{symbol.lower()}_{timeframe.lower()}_research"
    registry_result = None
    if registry is not None:
        registry_result = registry.create_version(
            strategy_key=strategy_key,
            version_number=strategy_version,
            symbol=symbol,
            timeframe=timeframe,
            rules={
                "entry_style": playbook.entry_style,
                "news_policy": playbook.news_policy,
                "break_even_trigger": playbook.break_even_trigger,
                "partial_close_rule": playbook.partial_close_rule,
                "max_losses_per_day": playbook.max_losses_per_day,
                "candidate_trade_rules": [
                    {
                        "action": rule.action,
                        "setups": rule.setups,
                        "entry_price": rule.entry_price,
                        "stop_loss": rule.stop_loss,
                        "take_profit": rule.take_profit,
                    }
                    for rule in rules
                    if rule.action in ("BUY", "SELL")
                ],
            },
            evidence={
                "source_video_id": video_id,
                "speaker_id": speaker_id,
                "transcript_rule_count": len(rules),
                "frame_reconciliation_count": len(reports),
                "frame_reconciliation_matches": sum(report.matched for report in reports),
                "research_only": True,
            },
        )

    summary = {
        "video_id": video_id,
        "speaker_id": speaker_id,
        "symbol": symbol,
        "timeframe": timeframe,
        "playbook": asdict(playbook),
        "decision_profile": decision_profile,
        "transcript_rules": [asdict(rule) for rule in rules],
        "smc_summary": {
            "current_trend": protected["current_trend"],
            "bos_count": len(protected["bos_events"]),
            "trend_shifts": len(protected["trend_shifts"]),
            "inducements": len(inducements["events"]),
            "fvgs": len(fvgs),
            "ifvgs": len(ifvgs),
            "bprs": len(bprs),
            "time_liquidity_pools": len(time_liquidity["pools"]),
            "po3_events": len(po3),
        },
        "reconciliation_reports": [asdict(report) for report in reports],
        "strategy_registry": registry_result,
        "pipeline_status": "research_completed_needs_review",
        "deferred_stages": [
            "OHLC strategy backtest bridge: not present in the current main branch",
            "Closed-loop auto self-learning: not present in the current main branch",
        ],
        "safety": {
            "live_execution_enabled": False,
            "ohlc_patterns_are_heuristics": True,
            "visual_annotations_are_not_ground_truth": True,
        },
    }
    if output_json_path is not None:
        path = Path(output_json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return {
        "summary": summary,
        "updated_playbook": playbook,
        "updated_knowledge": {},
    }
