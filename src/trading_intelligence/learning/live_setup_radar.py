"""Live Exness setup radar and annotated candlestick PNG chart generator."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from trading_intelligence.learning.trade_post_mortem import _compute_atr
from trading_intelligence.learning.trader_behavior_profile import TraderBehaviorProfile
from trading_intelligence.learning.trader_behavioral_playbook import TraderBehavioralPlaybook
from trading_intelligence.learning.trader_chart_simulator import (
    TraderChartAnalysis,
    analyze_chart_as_trader,
)


@dataclass(frozen=True)
class SetupRadarResult:
    symbol: str
    timeframe: str
    setup_status: str  # "READY_NOW" | "APPROACHING_TRIGGER" | "WAITING_CONFIRMATION" | "NO_SETUP_SKIP"
    current_price: float
    nearest_swing_high: float
    nearest_swing_low: float
    atr_14: float
    points_to_trigger: float
    trigger_condition: str
    analysis: dict[str, Any]
    detected_structures: list[str] = field(default_factory=list)
    historical_accuracy: dict[str, Any] = field(default_factory=dict)
    generated_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_structures_from_ohlc(candles: Sequence[dict[str, Any]]) -> list[str]:
    """Run deterministic OHLC market_structure analysis when timestamps are present."""
    if len(candles) < 10:
        return []
    norm: list[dict[str, Any]] = []
    for c in candles:
        ts = c.get("timestamp") or c.get("open_time")
        if not ts:
            return []
        norm.append({
            "timestamp": ts if isinstance(ts, str) else ts.isoformat(),
            "open": float(c["open"]),
            "high": float(c["high"]),
            "low": float(c["low"]),
            "close": float(c["close"]),
            "volume": float(c.get("volume", c.get("tick_volume", 0)) or 0),
        })
    try:
        from trading_intelligence.market_structure.market_structure import analyze_market_structure
        ms = analyze_market_structure(norm)
    except Exception:
        return []

    found: list[str] = []
    summary = ms.get("summary") or {}
    n_bars = len(norm)
    breaks = ms.get("structure_breaks") or []
    recent_breaks = [
        b for b in (breaks[-5:] if isinstance(breaks, list) else [])
        if not isinstance((b or {}).get("break_index"), int) or (b or {}).get("break_index", 0) >= n_bars - 10
    ]
    for b in recent_breaks:
        btype = str((b or {}).get("event_type") or (b or {}).get("break_type") or (b or {}).get("type") or "").lower()
        if "choch" in btype or "mss" in btype:
            found.append("mss")
        if "bos" in btype:
            found.append("bos")
    if (
        int(summary.get("liquidity_sweep_count") or 0) > 0
        or int(summary.get("time_based_liquidity_sweep_count") or 0) > 0
    ):
        found.append("liquidity_sweep")
    if int(summary.get("inducement_sequence_count") or 0) > 0:
        found.append("inducement")
    if ms.get("order_blocks"):
        found.append("ob")
    if ms.get("fair_value_gaps") or ms.get("inversion_fvgs") or ms.get("balanced_price_ranges") or ms.get("fvgs"):
        found.append("fvg")
    return sorted(set(found))


def _estimate_historical_accuracy(
    *,
    profile: TraderBehaviorProfile,
    symbol: str,
    timeframe: str,
    candles: Sequence[dict[str, Any]],
    playbook: TraderBehavioralPlaybook | None = None,
    structure_calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Causal walk-forward accuracy check over historical Exness OHLC candles."""
    if len(candles) < 35:
        return {"total_trades": 0, "wins": 0, "losses": 0, "win_rate_pct": None, "profit_factor": None, "net_r_multiple": 0.0}

    wins = 0
    losses = 0
    idx = 20
    while idx < len(candles) - 5:
        window = candles[max(0, idx - 20):idx + 1]
        struct_window = candles[max(0, idx - 50):idx + 1]
        bar_structures = _extract_structures_from_ohlc(struct_window)
        if structure_calibration and (structure_calibration.get("preferred_concepts")):
            bset = set(bar_structures)
            has_break = bool(bset & {"mss", "bos"})
            has_zone = bool(bset & {"liquidity_sweep", "fvg", "ob", "inducement"})
            if not (has_break and has_zone):
                idx += 1
                continue
        sim = analyze_chart_as_trader(
            profile=profile,
            playbook=playbook,
            symbol=symbol,
            timeframe=timeframe,
            candles=window,
            detected_structures=bar_structures,
            structure_calibration=structure_calibration,
        )
        if not sim.trader_would_take_trade or sim.predicted_action not in {"BUY", "SELL"}:
            idx += 1
            continue
        sl = sim.suggested_levels.get("stop_loss")
        tp = sim.suggested_levels.get("take_profit")
        if not isinstance(sl, (int, float)) or not isinstance(tp, (int, float)):
            idx += 1
            continue
        outcome = None
        exit_j = idx + 1
        for j in range(idx + 1, min(len(candles), idx + 25)):
            hi = float(candles[j]["high"])
            lo = float(candles[j]["low"])
            if sim.predicted_action == "BUY":
                if lo <= sl:
                    outcome = "loss"
                    exit_j = j
                    break
                if hi >= tp:
                    outcome = "win"
                    exit_j = j
                    break
            else:
                if hi >= sl:
                    outcome = "loss"
                    exit_j = j
                    break
                if lo <= tp:
                    outcome = "win"
                    exit_j = j
                    break
        if outcome == "win":
            wins += 1
            idx = exit_j + 1
        elif outcome == "loss":
            losses += 1
            idx = exit_j + 1
        else:
            idx += 1

    total = wins + losses
    win_rate = round((wins / total) * 100.0, 1) if total > 0 else None
    pf = round((wins * 2.0) / losses, 2) if losses > 0 else (round(float(wins * 2.0), 2) if wins > 0 else None)
    return {
        "total_trades": total,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": win_rate,
        "profit_factor": pf,
        "net_r_multiple": round((wins * 2.0) - losses, 2),
    }


def evaluate_live_setup_radar(
    *,
    profile: TraderBehaviorProfile,
    symbol: str,
    timeframe: str,
    candles: Sequence[dict[str, Any]],
    playbook: TraderBehavioralPlaybook | None = None,
    structure_calibration: dict[str, Any] | None = None,
    session: str | None = None,
    detected_structures: Sequence[str] = (),
) -> SetupRadarResult:
    """Evaluate when the next trader-style setup may trigger on live candles."""
    if len(candles) < 5:
        raise ValueError("At least 5 candles are required for setup radar.")

    atr = _compute_atr(candles)
    last_close = float(candles[-1]["close"])
    window = candles[-min(len(candles), 20):]
    swing_high = max(float(c["high"]) for c in window)
    swing_low = min(float(c["low"]) for c in window)

    auto_structures = list(detected_structures) if detected_structures else _extract_structures_from_ohlc(candles)
    hist_acc = _estimate_historical_accuracy(
        profile=profile,
        symbol=symbol,
        timeframe=timeframe,
        candles=candles,
        playbook=playbook,
        structure_calibration=structure_calibration,
    )
    analysis: TraderChartAnalysis = analyze_chart_as_trader(
        profile=profile,
        playbook=playbook,
        symbol=symbol,
        timeframe=timeframe,
        candles=candles,
        session=session,
        detected_structures=auto_structures,
        structure_calibration=structure_calibration,
    )

    dist_high = abs(swing_high - last_close)
    dist_low = abs(last_close - swing_low)
    nearest_dist = min(dist_high, dist_low)
    target_side = "resistance/MSS high" if dist_high <= dist_low else "support/MSS low"
    target_level = swing_high if dist_high <= dist_low else swing_low

    if analysis.predicted_action == "SKIP":
        status = "NO_SETUP_SKIP"
        trigger = f"Skipped by trader/guardrail rules: {'; '.join(analysis.trader_reasoning)}"
    elif analysis.predicted_action == "WAIT_CONFIRMATION":
        status = "WAITING_CONFIRMATION"
        trigger = (
            f"Price {last_close:.2f} is {nearest_dist:.2f} pts from {target_side} ({target_level:.2f}); "
            "wait for MSS/i-BOS + Inducement confirmation."
        )
    elif atr > 0 and nearest_dist <= 1.2 * atr:
        status = "APPROACHING_TRIGGER"
        trigger = (
            f"Setup approaching: {last_close:.2f} is {nearest_dist:.2f} pts "
            f"({nearest_dist / atr:.2f}x ATR) from {target_side} {target_level:.2f}."
        )
    else:
        status = "READY_NOW"
        trigger = (
            f"Active {analysis.predicted_action} bias at {last_close:.2f}; "
            f"watch {target_side} {target_level:.2f} for continuation/invalidation."
        )

    return SetupRadarResult(
        symbol=symbol,
        timeframe=timeframe,
        setup_status=status,
        current_price=round(last_close, 4),
        nearest_swing_high=round(swing_high, 4),
        nearest_swing_low=round(swing_low, 4),
        atr_14=round(atr, 4),
        points_to_trigger=round(nearest_dist, 4),
        trigger_condition=trigger,
        analysis=analysis.to_dict(),
        detected_structures=auto_structures,
        historical_accuracy=hist_acc,
    )


def render_setup_chart_png(
    candles: Sequence[dict[str, Any]],
    radar: SetupRadarResult,
    output_path: str | Path,
) -> Path:
    """Render an annotated TradingView-style monochrome candlestick chart PNG."""
    if not candles:
        raise ValueError("Cannot render chart with empty candles.")
    window = list(candles[-min(len(candles), 60):])
    w, h = 1280, 720
    pad_l, pad_r, pad_t, pad_b = 50, 130, 85, 55
    img = np.full((h, w, 3), 248, dtype=np.uint8)

    highs = [float(c["high"]) for c in window]
    lows = [float(c["low"]) for c in window]
    levels = radar.analysis.get("suggested_levels") or {}
    for lv_key in ("entry", "stop_loss", "take_profit"):
        lv = levels.get(lv_key)
        if isinstance(lv, (int, float)):
            highs.append(float(lv))
            lows.append(float(lv))

    p_max = max(highs)
    p_min = min(lows)
    span = max(p_max - p_min, 1e-6)
    p_max += span * 0.08
    p_min -= span * 0.08
    span = p_max - p_min

    def price_to_y(price: float) -> int:
        ratio = (p_max - price) / span
        return int(pad_t + ratio * (h - pad_t - pad_b))

    plot_w = w - pad_l - pad_r
    candle_area_w = int(plot_w * 0.80)
    for i in range(6):
        gy = int(pad_t + i * (h - pad_t - pad_b) / 5)
        cv2.line(img, (pad_l, gy), (w - pad_r, gy), (230, 230, 230), 1)
        g_price = p_max - i * span / 5
        cv2.putText(img, f"{g_price:.2f}", (w - pad_r + 10, gy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (70, 70, 70), 1)

    step = candle_area_w / max(len(window), 1)
    body_w = max(int(step * 0.6), 3)
    for idx, c in enumerate(window):
        o, hi, lo, cl = float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"])
        cx = int(pad_l + (idx + 0.5) * step)
        cv2.line(img, (cx, price_to_y(hi)), (cx, price_to_y(lo)), (60, 60, 60), 1)
        y1, y2 = min(price_to_y(o), price_to_y(cl)), max(price_to_y(o), price_to_y(cl))
        if y2 == y1:
            y2 += 1
        fill = (210, 210, 210) if cl >= o else (55, 55, 55)
        cv2.rectangle(img, (cx - body_w // 2, y1), (cx + body_w // 2, y2), fill, -1)
        cv2.rectangle(img, (cx - body_w // 2, y1), (cx + body_w // 2, y2), (40, 40, 40), 1)

    entry = levels.get("entry")
    sl = levels.get("stop_loss")
    tp = levels.get("take_profit")
    rr = levels.get("risk_reward")
    if isinstance(entry, (int, float)) and isinstance(sl, (int, float)) and isinstance(tp, (int, float)):
        overlay = img.copy()
        bx1 = int(pad_l + candle_area_w - max(step * 0.5, 4))
        bx2 = w - pad_r - 8
        y_ent, y_sl, y_tp = price_to_y(float(entry)), price_to_y(float(sl)), price_to_y(float(tp))
        cv2.rectangle(overlay, (bx1, min(y_ent, y_tp)), (bx2, max(y_ent, y_tp)), (175, 225, 185), -1)
        cv2.rectangle(overlay, (bx1, min(y_ent, y_sl)), (bx2, max(y_ent, y_sl)), (185, 185, 235), -1)
        img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
        cv2.line(img, (bx1, y_ent), (bx2, y_ent), (40, 40, 40), 2)
        cv2.line(img, (bx1, y_sl), (bx2, y_sl), (40, 40, 190), 1)
        cv2.line(img, (bx1, y_tp), (bx2, y_tp), (40, 140, 60), 1)
        ent_lbl = "PLANNED ENTRY" if radar.setup_status != "READY_NOW" else "ENTRY"
        cv2.putText(img, f"{ent_lbl}: {entry:.2f} (1:{rr or 2.0})", (bx1 + 6, y_ent - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (20, 20, 20), 1)
        cv2.putText(img, f"SL: {sl:.2f}", (bx1 + 6, y_sl - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (30, 30, 170), 1)
        cv2.putText(img, f"TP: {tp:.2f}", (bx1 + 6, y_tp + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (20, 110, 40), 1)

    for label, lv, col in (
        ("SWING HIGH / MSS", radar.nearest_swing_high, (30, 30, 180)),
        ("SWING LOW / LIQ", radar.nearest_swing_low, (160, 60, 30)),
    ):
        ly = price_to_y(lv)
        cv2.line(img, (pad_l, ly), (w - pad_r, ly), col, 1, cv2.LINE_AA)
        cv2.putText(img, f"{label}: {lv:.2f}", (pad_l + 8, max(pad_t + 16, ly - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1)

    cv2.rectangle(img, (0, 0), (w, 68), (30, 34, 42), -1)
    action = radar.analysis.get("predicted_action", "SKIP")
    verdict = radar.analysis.get("agent_guardrail_verdict", "CAUTION")
    cv2.putText(
        img,
        f"{radar.symbol} ({radar.timeframe}) | Status: {radar.setup_status} | Action: {action} | Guardrail: {verdict}",
        (20, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    acc = radar.historical_accuracy or {}
    acc_str = (
        f" | Hist WinRate: {acc['win_rate_pct']}% (PF={acc['profit_factor']}, N={acc['total_trades']})"
        if acc.get("total_trades", 0) > 0
        else ""
    )
    cv2.putText(img, (radar.trigger_condition + acc_str)[:118], (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 220, 255), 1)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out


def _to_exness_symbol(symbol: str) -> str:
    clean = symbol.strip().upper()
    if clean.endswith("M"):
        return clean[:-1] + "m"
    if clean in {"XAUUSD", "BTCUSD", "ETHUSD", "EURUSD", "GBPUSD", "USDJPY"}:
        return f"{clean}m"
    return symbol


def _default_lookback_hours(timeframe: str) -> int:
    tf = timeframe.strip().lower()
    if tf in {"1m", "3m"}:
        return 24
    if tf in {"5m", "15m", "30m"}:
        return 120
    return 720


def scan_exness_live_setup(
    *,
    profile: TraderBehaviorProfile,
    symbol: str | None = None,
    timeframe: str | None = None,
    lookback_hours: int | None = None,
    output_png: str | Path = "data/charts/live_setup_radar.png",
    playbook: TraderBehavioralPlaybook | None = None,
    structure_calibration: dict[str, Any] | None = None,
) -> tuple[SetupRadarResult, Path]:
    """Fetch live Exness MT5 candles, evaluate setup radar, and render annotated chart PNG."""
    from trading_intelligence.video.market_data import MetaTrader5HistoricalCandleProvider

    cal = structure_calibration or {}
    if not timeframe:
        timeframe = str(cal.get("primary_execution_timeframe") or "1h")
    if not symbol:
        dom_syms = cal.get("dominant_symbols") or ["XAUUSD"]
        symbol = _to_exness_symbol(str(dom_syms[0]))
    if lookback_hours is None:
        lookback_hours = _default_lookback_hours(timeframe)

    provider = MetaTrader5HistoricalCandleProvider()
    end_utc = datetime.now(UTC)
    start_utc = end_utc - timedelta(hours=lookback_hours)
    try:
        candles = provider.fetch_candles(
            symbol=symbol,
            start_utc=start_utc,
            end_utc=end_utc,
            timeframe=timeframe,
        )
    finally:
        provider.close()

    radar = evaluate_live_setup_radar(
        profile=profile,
        symbol=symbol,
        timeframe=timeframe,
        candles=candles,
        playbook=playbook,
        structure_calibration=structure_calibration,
    )
    png_path = render_setup_chart_png(candles, radar, output_png)
    return radar, png_path



def scan_trader_live_setups(
    *,
    trader_id: str,
    chunk_dir: str | Path,
    profile: TraderBehaviorProfile | None = None,
    playbook: TraderBehavioralPlaybook | None = None,
    output_dir: str | Path = "data/charts",
) -> tuple[dict[str, Any], list[tuple[SetupRadarResult, Path]]]:
    """Auto-calibrate trader's timeframe/symbols from chunk_dir and scan Exness live."""
    from trading_intelligence.learning.trader_chart_simulator import calibrate_trader_structure_style

    calib = calibrate_trader_structure_style(trader_id=trader_id, chunk_dir=chunk_dir)
    active_profile = profile or TraderBehaviorProfile(trader_id=trader_id)
    exec_tf = str(calib.get("primary_execution_timeframe") or "1h")
    raw_syms = calib.get("dominant_symbols") or ["XAUUSD"]
    exness_syms = [_to_exness_symbol(s) for s in raw_syms[:3]]

    results: list[tuple[SetupRadarResult, Path]] = []
    out_base = Path(output_dir)
    for sym in exness_syms:
        out_png = out_base / f"live_{sym.lower()}_{exec_tf}.png"
        radar, png = scan_exness_live_setup(
            profile=active_profile,
            symbol=sym,
            timeframe=exec_tf,
            output_png=out_png,
            playbook=playbook,
            structure_calibration=calib,
        )
        results.append((radar, png))
    return calib, results
