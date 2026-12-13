"""BTCUSDm M1 Trend-Pullback Scalper with Devil's Advocate NO-TRADE veto.

The performance figures in the original research note are user-supplied and are
not independently verified by this module. Backtests are research tools, not
proof of future profitability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

from trading_intelligence.candlestick import compute_atr, detect_engulfing
from strategy.usoil_swing_rr5_strategy import Candle


@dataclass(frozen=True)
class ScalpProposal:
    bar_index: int
    timestamp: datetime
    direction: str
    entry_price: float
    stop_loss: float
    tp1_price: float
    tp2_price: float
    risk: float
    spread: float
    m15_index: int


@dataclass(frozen=True)
class AdvocateVerdict:
    approved: bool
    objections: List[str] = field(default_factory=list)
    reason_summary: str = ""


@dataclass(frozen=True)
class ScalpOutcome:
    proposal: ScalpProposal
    verdict: AdvocateVerdict
    status: str
    exit_bar_index: int
    realized_r: float


def parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def ema_series(values: Sequence[float], period: int) -> List[float]:
    if period <= 0:
        raise ValueError("period must be positive")
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    result = [float(values[0])]
    for value in values[1:]:
        result.append(alpha * float(value) + (1.0 - alpha) * result[-1])
    return result


def rsi_series(values: Sequence[float], period: int = 14) -> List[float]:
    if period <= 0:
        raise ValueError("period must be positive")
    n = len(values)
    if n == 0:
        return []
    if n <= period:
        return [50.0] * n
    gains = [0.0] * n
    losses = [0.0] * n
    for i in range(1, n):
        change = float(values[i]) - float(values[i - 1])
        gains[i] = max(change, 0.0)
        losses[i] = max(-change, 0.0)
    avg_gain = sum(gains[1 : period + 1]) / period
    avg_loss = sum(losses[1 : period + 1]) / period
    result = [50.0] * n

    def value(gain: float, loss: float) -> float:
        if loss <= 0:
            return 100.0 if gain > 0 else 50.0
        rs = gain / loss
        return 100.0 - (100.0 / (1.0 + rs))

    result[period] = value(avg_gain, avg_loss)
    for i in range(period + 1, n):
        avg_gain = ((period - 1) * avg_gain + gains[i]) / period
        avg_loss = ((period - 1) * avg_loss + losses[i]) / period
        result[i] = value(avg_gain, avg_loss)
    return result


def resample_candles(
    candles: Sequence[Candle],
    dts: Sequence[datetime],
    minutes: int,
) -> Tuple[List[Candle], List[datetime]]:
    if minutes <= 0 or 60 % minutes != 0 and minutes < 60:
        raise ValueError("minutes must be positive and sub-hour intervals must divide 60")
    if len(candles) != len(dts):
        raise ValueError("candles and timestamps must have equal lengths")
    buckets: Dict[datetime, List[Candle]] = {}
    for candle, dt in zip(candles, dts):
        if minutes < 60:
            key = dt.replace(
                minute=(dt.minute // minutes) * minutes,
                second=0,
                microsecond=0,
            )
        else:
            hours = minutes // 60
            key = dt.replace(
                hour=(dt.hour // hours) * hours,
                minute=0,
                second=0,
                microsecond=0,
            )
        buckets.setdefault(key, []).append(candle)

    out_c: List[Candle] = []
    out_dt: List[datetime] = []
    for key in sorted(buckets):
        group = buckets[key]
        out_c.append(
            Candle(
                timestamp=key.isoformat().replace("+00:00", "Z"),
                open=group[0].open,
                high=max(item.high for item in group),
                low=min(item.low for item in group),
                close=group[-1].close,
                volume=sum(item.volume for item in group),
                spread=sum(item.spread for item in group) / len(group),
            )
        )
        out_dt.append(key)
    return out_c, out_dt


def adx_series(candles: Sequence[Candle], period: int = 14) -> List[float]:
    if period <= 0:
        raise ValueError("period must be positive")
    n = len(candles)
    if n == 0:
        return []
    if n < 2 * period + 1:
        return [0.0] * n

    tr = [0.0] * n
    plus_dm = [0.0] * n
    minus_dm = [0.0] * n
    for i in range(1, n):
        up = candles[i].high - candles[i - 1].high
        down = candles[i - 1].low - candles[i].low
        plus_dm[i] = up if up > down and up > 0 else 0.0
        minus_dm[i] = down if down > up and down > 0 else 0.0
        tr[i] = max(
            candles[i].high - candles[i].low,
            abs(candles[i].high - candles[i - 1].close),
            abs(candles[i].low - candles[i - 1].close),
        )

    atr_sum = sum(tr[1 : period + 1])
    plus_sum = sum(plus_dm[1 : period + 1])
    minus_sum = sum(minus_dm[1 : period + 1])
    dx = [0.0] * n
    for i in range(period, n):
        if i > period:
            atr_sum = atr_sum - atr_sum / period + tr[i]
            plus_sum = plus_sum - plus_sum / period + plus_dm[i]
            minus_sum = minus_sum - minus_sum / period + minus_dm[i]
        plus_di = 100.0 * plus_sum / atr_sum if atr_sum > 0 else 0.0
        minus_di = 100.0 * minus_sum / atr_sum if atr_sum > 0 else 0.0
        denominator = plus_di + minus_di
        dx[i] = 100.0 * abs(plus_di - minus_di) / denominator if denominator else 0.0

    adx = [0.0] * n
    first_adx_index = 2 * period - 1
    if first_adx_index >= n:
        return adx
    adx[first_adx_index] = sum(dx[period : first_adx_index + 1]) / period
    for i in range(first_adx_index + 1, n):
        adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period
    return adx


def devils_advocate_review(
    proposal: ScalpProposal,
    m1_candle: Candle,
    m1_atr_val: float,
    m1_rsi_val: float,
    m15_candles: Sequence[Candle],
    m15_ema20_val: float,
    m15_atr_val: float,
    max_objections: int = 0,
    m15_ema20_prev: Optional[float] = None,
    m15_adx_val: Optional[float] = None,
    max_m15_adx: Optional[float] = 42.0,
    vol_ratio: Optional[float] = None,
    max_vol_ratio: Optional[float] = None,
    max_hv_adx: Optional[float] = 36.0,
    block_hv_tight_sl: bool = True,
    min_hv_sl_atr: float = 1.8,
) -> AdvocateVerdict:
    """Apply adversarial veto rules to a proposed scalp."""
    objections: List[str] = []

    if m15_atr_val > 0:
        distance = (
            proposal.entry_price - m15_ema20_val
            if proposal.direction == "LONG"
            else m15_ema20_val - proposal.entry_price
        )
        if distance > 2.5 * m15_atr_val:
            objections.append("M15_OVEREXTENDED")

    candle_range = m1_candle.high - m1_candle.low
    if candle_range > 0:
        opposing_wick = (
            m1_candle.high - max(m1_candle.open, m1_candle.close)
            if proposal.direction == "LONG"
            else min(m1_candle.open, m1_candle.close) - m1_candle.low
        )
        if opposing_wick / candle_range > 0.30:
            objections.append("OPPOSING_WICK_REJECTION")

    if (
        proposal.direction == "LONG" and m1_rsi_val > 68.0
    ) or (
        proposal.direction == "SHORT" and m1_rsi_val < 32.0
    ):
        objections.append("RSI_EXHAUSTION")

    if m1_atr_val > 0 and candle_range > 2.5 * m1_atr_val:
        objections.append("CLIMAX_BAR")

    p15 = proposal.m15_index
    if p15 >= 12 and p15 < len(m15_candles):
        lookback = m15_candles[p15 - 12 : p15 + 1]
        if proposal.direction == "LONG":
            resistance = max(item.high for item in lookback)
            if proposal.entry_price < resistance < proposal.entry_price + proposal.risk:
                objections.append("BLOCKED_BY_M15_HIGH")
        else:
            support = min(item.low for item in lookback)
            if proposal.entry_price - proposal.risk < support < proposal.entry_price:
                objections.append("BLOCKED_BY_M15_LOW")

    if m15_ema20_prev is not None:
        slope = m15_ema20_val - m15_ema20_prev
        if (
            proposal.direction == "LONG" and slope <= 0.0
        ) or (
            proposal.direction == "SHORT" and slope >= 0.0
        ):
            objections.append("NO_TRADE_M15_COUNTER_SLOPE")

    if (
        max_m15_adx is not None
        and m15_adx_val is not None
        and m15_adx_val > max_m15_adx
    ):
        objections.append("NO_TRADE_ADX_EXHAUSTION")

    if (
        max_vol_ratio is not None
        and vol_ratio is not None
        and vol_ratio > max_vol_ratio
    ):
        objections.append("NO_TRADE_HIGH_VOLATILITY")

    if (
        max_hv_adx is not None
        and vol_ratio is not None
        and m15_adx_val is not None
        and vol_ratio > 1.3
        and m15_adx_val > max_hv_adx
    ):
        objections.append("NO_TRADE_HV_EXHAUSTION")

    if (
        block_hv_tight_sl
        and vol_ratio is not None
        and vol_ratio > 1.3
        and m1_atr_val > 0
        and proposal.risk / m1_atr_val < min_hv_sl_atr
    ):
        objections.append("NO_TRADE_HV_TIGHT_SL")

    approved = len(objections) <= max_objections
    summary = (
        "PASS (0 objections)"
        if not objections
        else f"{'APPROVED' if approved else 'NO TRADE'}: {', '.join(objections)}"
    )
    return AdvocateVerdict(approved, objections, summary)


def run_btc_scalp_backtest(
    m1_candles: Sequence[Candle],
    m1_dts: Sequence[datetime],
    max_objections: int = 0,
    min_m15_adx: float = 22.0,
    max_m15_adx: Optional[float] = 42.0,
    max_vol_ratio: Optional[float] = None,
    max_hv_adx: Optional[float] = 36.0,
    block_hv_tight_sl: bool = True,
    require_h4_macro: bool = True,
    max_spread_sl_ratio: float = 0.10,
    tp1_r: float = 1.0,
    tp2_r: float = 2.5,
) -> List[ScalpOutcome]:
    """Run causal M1 proposer plus Devil's Advocate backtest."""
    if len(m1_candles) != len(m1_dts):
        raise ValueError("m1_candles and m1_dts must have equal lengths")
    if tp1_r <= 0 or tp2_r <= tp1_r:
        raise ValueError("require 0 < tp1_r < tp2_r")

    m15, m15_dts = resample_candles(m1_candles, m1_dts, 15)
    h1, h1_dts = resample_candles(m1_candles, m1_dts, 60)
    h4, h4_dts = resample_candles(m1_candles, m1_dts, 240)

    m1_atr = compute_atr(m1_candles, 14)
    m15_atr = compute_atr(m15, 14)
    m1_rsi = rsi_series([c.close for c in m1_candles], 14)
    m1_ema20 = ema_series([c.close for c in m1_candles], 20)
    m15_ema20 = ema_series([c.close for c in m15], 20)
    m15_ema50 = ema_series([c.close for c in m15], 50)
    m15_adx = adx_series(m15, 14)
    h1_ema20 = ema_series([c.close for c in h1], 20)
    h1_ema50 = ema_series([c.close for c in h1], 50)
    h4_ema20 = ema_series([c.close for c in h4], 20)
    h4_ema50 = ema_series([c.close for c in h4], 50)

    outcomes: List[ScalpOutcome] = []
    busy_until = -1
    p15 = p1 = p4 = 0

    for i in range(60, len(m1_candles) - 2):
        if i <= busy_until:
            continue
        dt = m1_dts[i]
        while p15 + 1 < len(m15_dts) and m15_dts[p15 + 1] <= dt:
            p15 += 1
        while p1 + 1 < len(h1_dts) and h1_dts[p1 + 1] <= dt:
            p1 += 1
        while p4 + 1 < len(h4_dts) and h4_dts[p4 + 1] <= dt:
            p4 += 1

        if (
            p15 < 96
            or p1 < 50
            or (require_h4_macro and p4 < 50)
            or m15_adx[p15] < min_m15_adx
        ):
            continue

        candle, previous = m1_candles[i], m1_candles[i - 1]
        engulfing = detect_engulfing(previous, candle, i)
        if not engulfing:
            continue

        direction: Optional[str] = None
        risk = 0.0
        if (
            engulfing.direction == "BULLISH"
            and m15_ema20[p15] > m15_ema50[p15]
            and h1_ema20[p1] > h1_ema50[p1]
            and (not require_h4_macro or h4_ema20[p4] > h4_ema50[p4])
            and (
                previous.low <= m1_ema20[i - 1]
                or candle.low <= m1_ema20[i]
            )
        ):
            direction = "LONG"
            stop_loss = min(candle.low, previous.low) - 0.5 * m1_atr[i]
            risk = candle.close - stop_loss
        elif (
            engulfing.direction == "BEARISH"
            and m15_ema20[p15] < m15_ema50[p15]
            and h1_ema20[p1] < h1_ema50[p1]
            and (not require_h4_macro or h4_ema20[p4] < h4_ema50[p4])
            and (
                previous.high >= m1_ema20[i - 1]
                or candle.high >= m1_ema20[i]
            )
        ):
            direction = "SHORT"
            stop_loss = max(candle.high, previous.high) + 0.5 * m1_atr[i]
            risk = stop_loss - candle.close
        else:
            continue

        if risk <= 0 or candle.spread > max_spread_sl_ratio * risk:
            continue

        atr_window = sorted(m15_atr[max(0, p15 - 96) : p15])
        if len(atr_window) < 49:
            continue
        atr_median = atr_window[len(atr_window) // 2]
        vol_ratio = m15_atr[p15] / atr_median if atr_median > 0 else 1.0

        tp1_price = (
            candle.close + tp1_r * risk
            if direction == "LONG"
            else candle.close - tp1_r * risk
        )
        tp2_price = (
            candle.close + tp2_r * risk
            if direction == "LONG"
            else candle.close - tp2_r * risk
        )
        proposal = ScalpProposal(
            bar_index=i,
            timestamp=dt,
            direction=direction,
            entry_price=round(candle.close, 2),
            stop_loss=round(stop_loss, 2),
            tp1_price=round(tp1_price, 2),
            tp2_price=round(tp2_price, 2),
            risk=risk,
            spread=candle.spread,
            m15_index=p15,
        )

        verdict = devils_advocate_review(
            proposal,
            candle,
            m1_atr[i],
            m1_rsi[i],
            m15,
            m15_ema20[p15],
            m15_atr[p15],
            max_objections=max_objections,
            m15_ema20_prev=m15_ema20[p15 - 1],
            m15_adx_val=m15_adx[p15],
            max_m15_adx=max_m15_adx,
            vol_ratio=vol_ratio,
            max_vol_ratio=max_vol_ratio,
            max_hv_adx=max_hv_adx,
            block_hv_tight_sl=block_hv_tight_sl,
        )
        if not verdict.approved:
            continue

        active_stop = stop_loss
        tp1_hit = False
        realized = -candle.spread / risk
        remaining = 1.0
        for bar_index in range(i + 1, min(len(m1_candles), i + 180)):
            bar = m1_candles[bar_index]
            if direction == "LONG":
                if bar.low <= active_stop:
                    realized += remaining * ((active_stop - candle.close) / risk)
                    status = "WIN_BE" if tp1_hit else "LOSS"
                    outcomes.append(
                        ScalpOutcome(proposal, verdict, status, bar_index, round(realized, 3))
                    )
                    busy_until = bar_index
                    break
                if not tp1_hit and bar.high >= tp1_price:
                    tp1_hit = True
                    realized += 0.5 * tp1_r
                    remaining = 0.5
                    active_stop = candle.close
                if tp1_hit and bar.high >= tp2_price:
                    realized += 0.5 * tp2_r
                    outcomes.append(
                        ScalpOutcome(proposal, verdict, "WIN_FULL", bar_index, round(realized, 3))
                    )
                    busy_until = bar_index
                    break
            else:
                if bar.high >= active_stop:
                    realized += remaining * ((candle.close - active_stop) / risk)
                    status = "WIN_BE" if tp1_hit else "LOSS"
                    outcomes.append(
                        ScalpOutcome(proposal, verdict, status, bar_index, round(realized, 3))
                    )
                    busy_until = bar_index
                    break
                if not tp1_hit and bar.low <= tp1_price:
                    tp1_hit = True
                    realized += 0.5 * tp1_r
                    remaining = 0.5
                    active_stop = candle.close
                if tp1_hit and bar.low <= tp2_price:
                    realized += 0.5 * tp2_r
                    outcomes.append(
                        ScalpOutcome(proposal, verdict, "WIN_FULL", bar_index, round(realized, 3))
                    )
                    busy_until = bar_index
                    break

    return outcomes
