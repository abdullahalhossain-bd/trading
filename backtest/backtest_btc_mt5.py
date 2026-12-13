"""Professional MT5-style BTCUSDm M1 scalper backtester.

Includes compounding equity, 0.01-lot feasibility estimate, risk metrics,
1,000-run Monte Carlo stress testing, and loss forensics.

Usage:
    python backtest/backtest_btc_mt5.py path/to/BTCUSDm_M1.csv --balance 10 --risk-pct 1.0

Research only: historical results do not guarantee future performance. The
0.01-lot calculation is an estimate; confirm contract size, tick value, tick
size, margin and volume rules for the exact Exness BTCUSDm symbol.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from strategy.btcusd_m1_scalper import (  # noqa: E402
    ScalpOutcome,
    adx_series,
    resample_candles,
    run_btc_scalp_backtest,
)
from strategy.usoil_swing_rr5_strategy import Candle  # noqa: E402
from trading_intelligence.candlestick import compute_atr  # noqa: E402


def load_btc_csv(
    path: Path,
    point_value: float = 0.01,
    default_spread: float = 6.50,
) -> Tuple[List[Candle], List[datetime]]:
    """Load Exness MT5 tab-separated export or standard OHLC CSV."""
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    candles: List[Candle] = []
    dts: List[datetime] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.readline()
        handle.seek(0)
        delimiter = "\t" if "\t" in sample else ","
        reader = csv.DictReader(handle, delimiter=delimiter)
        for line_number, row in enumerate(reader, start=2):
            try:
                if "<DATE>" in row:
                    dt = datetime.strptime(
                        f"{row['<DATE>']} {row['<TIME>']}",
                        "%Y.%m.%d %H:%M:%S",
                    ).replace(tzinfo=timezone.utc)
                    timestamp = dt.isoformat().replace("+00:00", "Z")
                    spread = float(row.get("<SPREAD>") or 650) * point_value
                    candle = Candle(
                        timestamp,
                        float(row["<OPEN>"]),
                        float(row["<HIGH>"]),
                        float(row["<LOW>"]),
                        float(row["<CLOSE>"]),
                        float(row.get("<TICKVOL>") or 0.0),
                        spread,
                    )
                else:
                    timestamp = row["timestamp"]
                    dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    candle = Candle(
                        timestamp,
                        float(row["open"]),
                        float(row["high"]),
                        float(row["low"]),
                        float(row["close"]),
                        float(row.get("volume") or 0.0),
                        float(row.get("spread") or default_spread),
                    )
                if candle.high < candle.low or candle.high < max(candle.open, candle.close) or candle.low > min(candle.open, candle.close):
                    raise ValueError("invalid OHLC relationship")
                candles.append(candle)
                dts.append(dt)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid CSV row {line_number}: {exc}") from exc

    if not candles:
        raise ValueError(f"No candles found in CSV: {path}")
    if any(dts[i] < dts[i - 1] for i in range(1, len(dts))):
        raise ValueError("CSV timestamps must be sorted in ascending order")
    return candles, dts


def monte_carlo_sim(
    rs: List[float],
    initial_balance: float,
    risk_pct: float,
    runs: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Shuffle trade R outcomes to estimate sequence-risk sensitivity."""
    if not rs:
        return {
            "median_final": initial_balance,
            "p05_final": initial_balance,
            "p95_dd_pct": 0.0,
            "worst_dd_pct": 0.0,
        }
    rng = random.Random(seed)
    drawdowns: List[float] = []
    finals: List[float] = []
    fraction = risk_pct / 100.0

    for _ in range(runs):
        shuffled = rs[:]
        rng.shuffle(shuffled)
        balance = peak = initial_balance
        max_drawdown = 0.0
        for result_r in shuffled:
            balance *= max(0.0, 1.0 + result_r * fraction)
            peak = max(peak, balance)
            drawdown = 100.0 * (peak - balance) / peak if peak > 0 else 0.0
            max_drawdown = max(max_drawdown, drawdown)
        drawdowns.append(max_drawdown)
        finals.append(balance)

    drawdowns.sort()
    finals.sort()
    return {
        "median_final": finals[len(finals) // 2],
        "p05_final": finals[max(0, int(0.05 * len(finals)))],
        "p95_dd_pct": drawdowns[min(len(drawdowns) - 1, int(0.95 * len(drawdowns)))],
        "worst_dd_pct": drawdowns[-1],
    }


def print_loss_forensics(
    outcomes: List[ScalpOutcome],
    m1_candles: Sequence[Candle],
    m15_atr: Sequence[float],
    m15_adx: Sequence[float],
) -> None:
    losses = [outcome for outcome in outcomes if outcome.status == "LOSS"]
    count = len(losses)
    if not count:
        print("  Loss Forensics  : 0 losses.")
        return

    direct_sl = went_mid = near_tp1 = quick_fail = 0
    high_vol_losses = adx_exhausted = 0

    for outcome in losses:
        proposal = outcome.proposal
        if outcome.exit_bar_index - proposal.bar_index <= 3:
            quick_fail += 1

        mfe_r = 0.0
        end_index = min(outcome.exit_bar_index + 1, len(m1_candles))
        for index in range(proposal.bar_index + 1, end_index):
            bar = m1_candles[index]
            if proposal.direction == "LONG":
                mfe_r = max(mfe_r, (bar.high - proposal.entry_price) / proposal.risk)
            else:
                mfe_r = max(mfe_r, (proposal.entry_price - bar.low) / proposal.risk)

        if mfe_r < 0.25:
            direct_sl += 1
        elif mfe_r < 0.80:
            went_mid += 1
        else:
            near_tp1 += 1

        p15 = proposal.m15_index
        if 96 <= p15 < len(m15_atr):
            history = sorted(m15_atr[p15 - 96 : p15])
            if history:
                median_atr = history[len(history) // 2]
                if median_atr > 0 and m15_atr[p15] / median_atr > 1.3:
                    high_vol_losses += 1
        if 0 <= p15 < len(m15_adx) and m15_adx[p15] > 42.0:
            adx_exhausted += 1

    print(f"  Loss Forensics ({count} Losses):")
    print(f"    - Direct SL (<0.25R MFE)       : {direct_sl:3d} ({100*direct_sl/count:4.1f}%) | Quick <=3m Stop-Out : {quick_fail:3d} ({100*quick_fail/count:4.1f}%)")
    print(f"    - Went 0.25-0.80R -> Reversed  : {went_mid:3d} ({100*went_mid/count:4.1f}%) | MFE >=0.80R         : {near_tp1:3d} ({100*near_tp1/count:4.1f}%)")
    print(f"    - High-Vol Spike (>1.3x ATR)   : {high_vol_losses:3d} ({100*high_vol_losses/count:4.1f}%) | Exhausted M15 ADX>42: {adx_exhausted:3d} ({100*adx_exhausted/count:4.1f}%)")


def analyze_mt5_report(
    label: str,
    outcomes: List[ScalpOutcome],
    m1_candles: Sequence[Candle],
    m15_atr: Sequence[float],
    m15_adx: Sequence[float],
    initial_balance: float = 10.0,
    risk_pct: float = 1.0,
    min_lot: float = 0.01,
) -> None:
    returns_r = [outcome.realized_r for outcome in outcomes]
    count = len(returns_r)
    if not count:
        print(f"{label}: No trades.")
        return
    if initial_balance <= 0 or not 0 < risk_pct <= 100 or min_lot <= 0:
        raise ValueError("balance, risk percentage, and min lot must be positive; risk_pct must be <= 100")

    wins = [value for value in returns_r if value > 0]
    losses = [value for value in returns_r if value <= 0]
    win_rate = 100.0 * len(wins) / count
    expectancy = sum(returns_r) / count
    gross_win_r = sum(wins)
    gross_loss_r = abs(sum(losses))
    profit_factor = gross_win_r / gross_loss_r if gross_loss_r else math.inf

    equity_r = peak_r = max_dd_r = 0.0
    current_wins = current_losses = max_wins = max_losses = 0
    for value in returns_r:
        equity_r += value
        peak_r = max(peak_r, equity_r)
        max_dd_r = max(max_dd_r, peak_r - equity_r)
        if value > 0:
            current_wins += 1
            current_losses = 0
            max_wins = max(max_wins, current_wins)
        else:
            current_losses += 1
            current_wins = 0
            max_losses = max(max_losses, current_losses)

    fraction = risk_pct / 100.0
    balance = peak_balance = initial_balance
    max_dd_usd = max_dd_pct = gross_profit_usd = gross_loss_usd = 0.0
    min_required_balance = 0.0

    for outcome in outcomes:
        risk_usd = balance * fraction
        pnl = risk_usd * outcome.realized_r
        if pnl > 0:
            gross_profit_usd += pnl
        else:
            gross_loss_usd += abs(pnl)
        balance = max(0.0, balance + pnl)
        peak_balance = max(peak_balance, balance)
        max_dd_usd = max(max_dd_usd, peak_balance - balance)
        drawdown_pct = 100.0 * (peak_balance - balance) / peak_balance if peak_balance else 0.0
        max_dd_pct = max(max_dd_pct, drawdown_pct)
        required = (outcome.proposal.risk * min_lot) / fraction
        min_required_balance = max(min_required_balance, required)

    net_usd = balance - initial_balance
    return_pct = 100.0 * net_usd / initial_balance
    recovery_factor = (equity_r / max_dd_r) if max_dd_r > 0 else math.inf
    mean_r = expectancy
    std_r = math.sqrt(sum((value - mean_r) ** 2 for value in returns_r) / count)
    downside_r = math.sqrt(sum(min(0.0, value) ** 2 for value in returns_r) / count)
    sharpe = mean_r / std_r * math.sqrt(count) if std_r else 0.0
    sortino = mean_r / downside_r * math.sqrt(count) if downside_r else 0.0
    half = count // 2
    monte_carlo = monte_carlo_sim(returns_r, initial_balance, risk_pct, runs=1000)

    print(f"================ MT5 REPORT: {label} ================")
    print(f"  Initial Deposit : ${initial_balance:,.2f} | Risk/Trade : {risk_pct:.2f}%")
    print(f"  Ending Balance  : ${balance:,.2f} | Net Profit : ${net_usd:+,.2f} ({return_pct:+.2f}%)")
    print(f"  Gross Profit    : +${gross_profit_usd:,.2f} | Gross Loss : -${gross_loss_usd:,.2f}")
    print(f"  Total Trades    : {count} (Wins={len(wins)}, Losses={len(losses)}) | Win Rate : {win_rate:.1f}%")
    print(f"  Profit Factor   : {profit_factor:.2f} | Expectancy : {expectancy:+.3f}R | Net R : {equity_r:+.2f}R")
    print(f"  Max Drawdown    : {max_dd_r:.2f}R | ${max_dd_usd:,.2f} ({max_dd_pct:.2f}%) | Recovery Factor : {recovery_factor:.2f}")
    print(f"  Sharpe / Sortino: {sharpe:.2f} / {sortino:.2f} | Max Win/Loss Streak : {max_wins} / {max_losses}")
    print(f"  H1 / H2 Split   : {sum(returns_r[:half]):+.2f}R / {sum(returns_r[half:]):+.2f}R")
    print(f"  Monte Carlo 1000: Median Final=${monte_carlo['median_final']:,.2f} | 95%-Worst Final=${monte_carlo['p05_final']:,.2f} | 95%-Worst DD={monte_carlo['p95_dd_pct']:.2f}%")
    print(f"  MT5 0.01-Lot Estimate: Balance about ${min_required_balance:,.2f} needed for 1% risk at the largest observed stop (symbol contract specs must be verified).")
    print_loss_forensics(outcomes, m1_candles, m15_atr, m15_adx)
    print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MT5-style BTCUSDm M1 Scalper + Devil's Advocate backtester"
    )
    parser.add_argument("csv_path", type=Path, help="Exness MT5 or standard OHLC CSV")
    parser.add_argument("--balance", type=float, default=10.0, help="Initial USD balance")
    parser.add_argument("--risk-pct", type=float, default=1.0, help="Risk percentage per trade")
    parser.add_argument("--point-value", type=float, default=0.01, help="MT5 spread points to price conversion")
    parser.add_argument("--default-spread", type=float, default=6.50, help="Spread used for standard CSV without spread column")
    args = parser.parse_args()

    if args.balance <= 0 or not 0 < args.risk_pct <= 100:
        parser.error("--balance must be positive and --risk-pct must be in (0, 100]")

    m1, datetimes = load_btc_csv(
        args.csv_path,
        point_value=args.point_value,
        default_spread=args.default_spread,
    )
    m15, _ = resample_candles(m1, datetimes, 15)
    m15_atr = compute_atr(m15, 14)
    m15_adx = adx_series(m15, 14)

    print(f"Loaded {len(m1):,} BTCUSDm M1 candles ({m1[0].timestamp} -> {m1[-1].timestamp})\n")

    balanced = run_btc_scalp_backtest(
        m1,
        datetimes,
        max_objections=0,
        max_m15_adx=None,
        max_hv_adx=36.0,
        block_hv_tight_sl=False,
    )
    high_accuracy = run_btc_scalp_backtest(
        m1,
        datetimes,
        max_objections=0,
        max_m15_adx=42.0,
        max_hv_adx=36.0,
        block_hv_tight_sl=True,
    )

    analyze_mt5_report(
        "DA Balanced (M15 Slope + HV_ADX)",
        balanced,
        m1,
        m15_atr,
        m15_adx,
        args.balance,
        args.risk_pct,
    )
    analyze_mt5_report(
        "DA High-Acc (All NO TRADE Rules)",
        high_accuracy,
        m1,
        m15_atr,
        m15_adx,
        args.balance,
        args.risk_pct,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
