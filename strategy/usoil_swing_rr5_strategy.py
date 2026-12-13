"""USOIL (WTI / USOILm) M5 -> H4 Liquidity Pool 1:5+ R:R Swing Sniper Strategy.

The performance figures in this module's original research notes are user-supplied
claims and are not independently verified by this code.

Core rules:
- Causal H4 swing/equal-high/equal-low liquidity pools (left=3, right=3).
- M5 liquidity sweep, market-structure shift, and real FVG (no OTE fallback).
- FVG 50% consequent encroachment limit entry, valid for up to six M5 bars.
- Stop beyond sweep wick with an ATR(14) buffer; spread constrained against risk.
- Scale out 30% at 2R, 30% at 4R, and manage the remaining runner to the H4 pool.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum


class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class PoolType(str, Enum):
    BSL = "BSL"
    SSL = "SSL"
    EQH = "EQH"
    EQL = "EQL"


@dataclass(frozen=True)
class Candle:
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    spread: float = 0.02


@dataclass(frozen=True)
class LiquidityPool:
    price: float
    pool_type: PoolType
    bar_index: int
    known_after: datetime
    strength: int = 1


@dataclass(frozen=True)
class SwingSetup:
    direction: Direction
    setup_bar_index: int
    sweep_bar_index: int
    mss_bar_index: int
    timestamp: datetime
    entry_price: float
    stop_loss: float
    take_profit_final: float
    target_pool: LiquidityPool
    rr_ratio: float
    fvg_zone: tuple[float, float]
    spread: float
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TradeResult:
    setup: SwingSetup
    status: str
    entry_bar_index: int | None
    exit_bar_index: int | None
    realized_r: float
    max_favorable_r: float


def parse_ts(ts: str) -> datetime:
    parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return parsed


def compute_atr(candles: Sequence[Candle], period: int = 14) -> list[float]:
    if period <= 0:
        raise ValueError("period must be positive")
    if not candles:
        return []
    true_ranges: list[float] = []
    for i, candle in enumerate(candles):
        if i == 0:
            true_ranges.append(candle.high - candle.low)
        else:
            previous_close = candles[i - 1].close
            true_ranges.append(
                max(
                    candle.high - candle.low,
                    abs(candle.high - previous_close),
                    abs(candle.low - previous_close),
                )
            )
    return [
        sum(true_ranges[max(0, i - period + 1) : i + 1])
        / len(true_ranges[max(0, i - period + 1) : i + 1])
        for i in range(len(true_ranges))
    ]


def resample_to_h4(m5_candles: Sequence[Candle]) -> list[Candle]:
    buckets: dict[datetime, list[Candle]] = {}
    for candle in m5_candles:
        dt = parse_ts(candle.timestamp)
        bucket = dt.replace(hour=(dt.hour // 4) * 4, minute=0, second=0, microsecond=0)
        buckets.setdefault(bucket, []).append(candle)

    output: list[Candle] = []
    for bucket in sorted(buckets):
        group = sorted(buckets[bucket], key=lambda c: parse_ts(c.timestamp))
        output.append(
            Candle(
                timestamp=bucket.isoformat().replace("+00:00", "Z"),
                open=group[0].open,
                high=max(c.high for c in group),
                low=min(c.low for c in group),
                close=group[-1].close,
                volume=sum(c.volume for c in group),
                spread=sum(c.spread for c in group) / len(group),
            )
        )
    return output


def detect_causal_h4_pools(
    h4_candles: Sequence[Candle],
    eq_tolerance_pct: float = 0.002,
    left: int = 3,
    right: int = 3,
) -> list[LiquidityPool]:
    """Detect confirmed H4 swing pools; each pool is usable only after confirmation."""
    if left < 1 or right < 1:
        raise ValueError("left and right must be at least 1")
    n = len(h4_candles)
    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []

    for i in range(left, n - right):
        high = h4_candles[i].high
        low = h4_candles[i].low
        neighbors = [j for j in range(i - left, i + right + 1) if j != i]
        if all(h4_candles[j].high <= high for j in neighbors):
            swing_highs.append((i, high))
        if all(h4_candles[j].low >= low for j in neighbors):
            swing_lows.append((i, low))

    pools: list[LiquidityPool] = []

    def add_clusters(
        swings: list[tuple[int, float]], high_side: bool
    ) -> None:
        used = set()
        for i, (first_idx, first_price) in enumerate(swings):
            if i in used:
                continue
            cluster = [(first_idx, first_price)]
            for j in range(i + 1, len(swings)):
                idx, price = swings[j]
                denominator = max(abs(first_price), 1e-9)
                if abs(price - first_price) / denominator <= eq_tolerance_pct:
                    cluster.append((idx, price))
                    used.add(j)

            last_idx = cluster[-1][0]
            confirmation_idx = last_idx + right
            known_after = parse_ts(h4_candles[confirmation_idx].timestamp) + timedelta(hours=4)
            equal = len(cluster) >= 2
            if high_side:
                pool_type = PoolType.EQH if equal else PoolType.BSL
                price = max(p for _, p in cluster) if equal else first_price
            else:
                pool_type = PoolType.EQL if equal else PoolType.SSL
                price = min(p for _, p in cluster) if equal else first_price
            pools.append(
                LiquidityPool(
                    price=price,
                    pool_type=pool_type,
                    bar_index=last_idx,
                    known_after=known_after,
                    strength=len(cluster),
                )
            )

    add_clusters(swing_highs, high_side=True) if swing_highs else None
    add_clusters(swing_lows, high_side=False) if swing_lows else None
    return sorted(pools, key=lambda p: (p.known_after, p.price))


def _find_fvg(
    candles: Sequence[Candle],
    start_idx: int,
    end_idx: int,
    direction: Direction,
) -> tuple[float, float] | None:
    for i in range(end_idx, max(1, start_idx) - 1, -1):
        if i < 2:
            continue
        first, third = candles[i - 2], candles[i]
        if direction == Direction.LONG and third.low > first.high:
            return first.high, third.low
        if direction == Direction.SHORT and third.high < first.low:
            return third.high, first.low
    return None


def generate_usoil_swing_setups(
    m5_candles: Sequence[Candle],
    h4_pools: Sequence[LiquidityPool],
    min_rr: float = 5.0,
    max_rr: float = 10.0,
    sl_atr_buffer: float = 0.35,
    max_spread_sl_ratio: float = 0.20,
    swing_lookback: int = 12,
    mss_window: int = 6,
    max_pool_age_days: int = 45,
    skip_asian: bool = False,
) -> list[SwingSetup]:
    """Generate causal M5 sweep -> MSS -> real FVG 50% CE setups."""
    if min_rr <= 0 or max_rr < min_rr:
        raise ValueError("Require 0 < min_rr <= max_rr")
    if swing_lookback < 2 or mss_window < 1:
        raise ValueError("swing_lookback and mss_window must be positive")
    if len(m5_candles) < swing_lookback + 5:
        return []

    atrs = compute_atr(m5_candles, period=14)
    setups: list[SwingSetup] = []
    used_sweeps = set()

    for i in range(swing_lookback, len(m5_candles) - 2):
        if i in used_sweeps:
            continue
        bar = m5_candles[i]
        atr = atrs[i]
        if atr <= 0:
            continue

        window = m5_candles[i - swing_lookback : i]
        previous_low = min(c.low for c in window)
        previous_high = max(c.high for c in window)

        candidates = []
        if bar.low < previous_low and bar.close > previous_low:
            candidates.append((Direction.LONG, bar.low))
        elif bar.high > previous_high and bar.close < previous_high:
            candidates.append((Direction.SHORT, bar.high))

        for direction, sweep_wick in candidates:
            if direction == Direction.LONG:
                mss_level = max(
                    c.high for c in m5_candles[max(0, i - 5) : i]
                )
            else:
                mss_level = min(
                    c.low for c in m5_candles[max(0, i - 5) : i]
                )

            for k in range(i + 1, min(len(m5_candles), i + 1 + mss_window)):
                confirm = m5_candles[k]
                mss = (
                    confirm.close > mss_level
                    if direction == Direction.LONG
                    else confirm.close < mss_level
                )
                if not mss:
                    continue

                timestamp = parse_ts(confirm.timestamp)
                if skip_asian and timestamp.hour < 7:
                    break
                fvg = _find_fvg(m5_candles, i, k, direction)
                if fvg is None:
                    break

                entry = (fvg[0] + fvg[1]) / 2.0
                stop = (
                    sweep_wick - sl_atr_buffer * atr
                    if direction == Direction.LONG
                    else sweep_wick + sl_atr_buffer * atr
                )
                risk = entry - stop if direction == Direction.LONG else stop - entry
                spread = confirm.spread
                if risk <= 0 or spread > max_spread_sl_ratio * risk:
                    break

                if direction == Direction.LONG:
                    eligible = [
                        p
                        for p in h4_pools
                        if p.pool_type in (PoolType.BSL, PoolType.EQH)
                        and p.known_after <= timestamp
                        and timestamp - p.known_after <= timedelta(days=max_pool_age_days)
                        and p.price > entry
                        and min_rr <= (p.price - entry) / risk <= max_rr
                    ]
                    target = min(eligible, key=lambda p: p.price - entry) if eligible else None
                    notes = ["SSL Sweep", "Bullish MSS", "FVG 50% CE"]
                else:
                    eligible = [
                        p for p in h4_pools
                        if p.pool_type in (PoolType.SSL, PoolType.EQL)
                        and p.known_after <= timestamp
                        and timestamp - p.known_after <= timedelta(days=max_pool_age_days)
                        and p.price < entry
                        and min_rr <= (entry - p.price) / risk <= max_rr
                    ]
                    target = max(eligible, key=lambda p: p.price) if eligible else None
                    notes = ["BSL Sweep", "Bearish MSS", "FVG 50% CE"]

                if target is None:
                    break
                rr = (
                    (target.price - entry) / risk
                    if direction == Direction.LONG
                    else (entry - target.price) / risk
                )
                setups.append(
                    SwingSetup(
                        direction=direction,
                        setup_bar_index=k,
                        sweep_bar_index=i,
                        mss_bar_index=k,
                        timestamp=timestamp,
                        entry_price=round(entry, 5),
                        stop_loss=round(stop, 5),
                        take_profit_final=round(target.price, 5),
                        target_pool=target,
                        rr_ratio=round(rr, 2),
                        fvg_zone=(round(fvg[0], 5), round(fvg[1], 5)),
                        spread=spread,
                        notes=notes + [f"H4 {target.pool_type.value}"],
                    )
                )
                used_sweeps.add(i)
                break
            if i in used_sweeps:
                break

    return setups


def simulate_swing_trade(
    m5_candles: Sequence[Candle],
    setup: SwingSetup,
    max_wait_bars: int = 6,
    tp1_r: float = 2.0,
    tp1_weight: float = 0.30,
    tp2_r: float = 4.0,
    tp2_weight: float = 0.30,
) -> TradeResult:
    """Simulate limit fill and staged exits; conservative stop-first same-bar handling."""
    entry, initial_sl = setup.entry_price, setup.stop_loss
    risk = abs(entry - initial_sl)
    if risk <= 0 or max_wait_bars < 1:
        return TradeResult(setup, "NO_FILL", None, None, 0.0, 0.0)
    if tp1_weight < 0 or tp2_weight < 0 or tp1_weight + tp2_weight > 1:
        raise ValueError("TP weights must be non-negative and sum to at most 1")

    entry_bar = None
    start_bar = setup.setup_bar_index + 1
    end_bar = min(len(m5_candles), start_bar + max_wait_bars)
    for bar_index in range(start_bar, end_bar):
        candle = m5_candles[bar_index]
        if candle.low <= entry <= candle.high:
            entry_bar = bar_index
            break
    if entry_bar is None:
        return TradeResult(setup, "NO_FILL", None, None, 0.0, 0.0)

    remaining_weight = 1.0
    active_sl = initial_sl
    tp1_hit = tp2_hit = False
    realized_r = -(setup.spread / risk)
    max_favorable_r = 0.0
    tp1_price = (
        entry + tp1_r * risk
        if setup.direction == Direction.LONG
        else entry - tp1_r * risk
    )
    tp2_price = (
        entry + tp2_r * risk
        if setup.direction == Direction.LONG
        else entry - tp2_r * risk
    )
    target_price = setup.take_profit_final

    for bar_index in range(entry_bar + 1, len(m5_candles)):
        candle = m5_candles[bar_index]
        if setup.direction == Direction.LONG:
            max_favorable_r = max(max_favorable_r, (candle.high - entry) / risk)
            if candle.low <= active_sl:
                realized_r += remaining_weight * ((active_sl - entry) / risk)
                status = (
                    "WIN_TRAILING"
                    if tp2_hit
                    else ("WIN_PARTIAL_BE" if tp1_hit else "LOSS")
                )
                return TradeResult(
                    setup,
                    status,
                    entry_bar,
                    bar_index,
                    round(realized_r, 3),
                    round(max_favorable_r, 2),
                )
            if not tp1_hit and candle.high >= tp1_price:
                tp1_hit = True
                realized_r += tp1_weight * tp1_r
                remaining_weight -= tp1_weight
                active_sl = entry
            if tp1_hit and not tp2_hit and candle.high >= tp2_price:
                tp2_hit = True
                realized_r += tp2_weight * tp2_r
                remaining_weight -= tp2_weight
                active_sl = tp1_price
            if tp2_hit and candle.high >= target_price:
                realized_r += remaining_weight * setup.rr_ratio
                return TradeResult(
                    setup,
                    "WIN_FULL",
                    entry_bar,
                    bar_index,
                    round(realized_r, 3),
                    round(max_favorable_r, 2),
                )
        else:
            max_favorable_r = max(max_favorable_r, (entry - candle.low) / risk)
            if candle.high >= active_sl:
                realized_r += remaining_weight * ((entry - active_sl) / risk)
                status = "WIN_TRAILING" if tp2_hit else ("WIN_PARTIAL_BE" if tp1_hit else "LOSS")
                return TradeResult(
                    setup,
                    status,
                    entry_bar,
                    bar_index,
                    round(realized_r, 3),
                    round(max_favorable_r, 2),
                )
            if not tp1_hit and candle.low <= tp1_price:
                tp1_hit = True
                realized_r += tp1_weight * tp1_r
                remaining_weight -= tp1_weight
                active_sl = entry
            if tp1_hit and not tp2_hit and candle.low <= tp2_price:
                tp2_hit = True
                realized_r += tp2_weight * tp2_r
                remaining_weight -= tp2_weight
                active_sl = tp1_price
            if tp2_hit and candle.low <= target_price:
                realized_r += remaining_weight * setup.rr_ratio
                return TradeResult(
                    setup,
                    "WIN_FULL",
                    entry_bar,
                    bar_index,
                    round(realized_r, 3),
                    round(max_favorable_r, 2),
                )

    return TradeResult(
        setup,
        "OPEN",
        entry_bar,
        len(m5_candles) - 1,
        round(realized_r, 3),
        round(max_favorable_r, 2),
    )
