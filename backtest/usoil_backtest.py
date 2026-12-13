"""Backtester for USOIL M5 -> H4 Swing Sniper Strategy on Exness MT5 or Yahoo CSV.

Usage:
    python backtest/usoil_backtest.py path/to/USOILm_M5.csv [--skip-asian]
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List

# Allow direct execution as: python backtest/usoil_backtest.py ...
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from strategy.usoil_swing_rr5_strategy import (
    Candle,
    TradeResult,
    detect_causal_h4_pools,
    generate_usoil_swing_setups,
    resample_to_h4,
    simulate_swing_trade,
)


def load_mt5_or_standard_csv(
    path: Path, point_value: float = 0.001, default_spread: float = 0.02
) -> List[Candle]:
    """Auto-detect Exness MT5 tab-separated CSV or standard comma CSV."""
    candles: List[Candle] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.readline()
        f.seek(0)
        delimiter = "\t" if "\t" in sample else ","
        reader = csv.DictReader(f, delimiter=delimiter)
        for row in reader:
            if "<DATE>" in row:
                dt = datetime.strptime(
                    f"{row['<DATE>']} {row['<TIME>']}", "%Y.%m.%d %H:%M:%S"
                ).replace(tzinfo=timezone.utc)
                ts = dt.isoformat().replace("+00:00", "Z")
                sp = int(row.get("<SPREAD>") or 20) * point_value
                candles.append(
                    Candle(
                        timestamp=ts,
                        open=float(row["<OPEN>"]),
                        high=float(row["<HIGH>"]),
                        low=float(row["<LOW>"]),
                        close=float(row["<CLOSE>"]),
                        volume=float(row.get("<TICKVOL>") or 0.0),
                        spread=sp,
                    )
                )
            else:
                candles.append(
                    Candle(
                        timestamp=row["timestamp"],
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=float(row.get("volume") or 0.0),
                        spread=default_spread,
                    )
                )
    return candles


def run_backtest(csv_path: Path, skip_asian: bool = False) -> List[TradeResult]:
    m5 = load_mt5_or_standard_csv(csv_path)
    if not m5:
        raise ValueError(f"No candles found in CSV: {csv_path}")

    h4 = resample_to_h4(m5)
    h4_pools = detect_causal_h4_pools(
        h4, eq_tolerance_pct=0.002, left=3, right=3
    )

    setups = generate_usoil_swing_setups(
        m5_candles=m5,
        h4_pools=h4_pools,
        min_rr=5.0,
        sl_atr_buffer=0.35,
        max_spread_sl_ratio=0.20,
        skip_asian=skip_asian,
    )

    outcomes: List[TradeResult] = []
    busy_until = -1
    for setup in setups:
        if setup.setup_bar_index <= busy_until:
            continue
        result = simulate_swing_trade(
            m5,
            setup,
            max_wait_bars=6,
            tp1_r=2.0,
            tp1_weight=0.30,
            tp2_r=4.0,
            tp2_weight=0.30,
        )
        if result.status in ("NO_FILL", "OPEN"):
            continue
        if result.exit_bar_index is not None:
            busy_until = result.exit_bar_index
        outcomes.append(result)

    rs = [outcome.realized_r for outcome in outcomes]
    wins = [r for r in rs if r > 0]
    full5 = sum(1 for outcome in outcomes if outcome.status == "WIN_FULL")
    equity = peak = max_dd = 0.0
    for r in rs:
        equity += r
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)

    gross_wins = sum(r for r in rs if r > 0)
    gross_losses = abs(sum(r for r in rs if r <= 0))
    profit_factor = gross_wins / gross_losses if gross_losses > 0 else 99.0
    half = len(rs) // 2

    mode = "Skip Asian (07-23 UTC)" if skip_asian else "All-Hours (24h)"
    print(f"=== USOIL M5->H4 Swing Sniper Backtest [{mode}] ===")
    print(f"Data       : {len(m5)} M5 bars ({m5[0].timestamp} -> {m5[-1].timestamp})")
    print(f"H4 Pools   : {len(h4_pools)}")
    win_rate = 100 * len(wins) / len(outcomes) if outcomes else 0.0
    print(
        f"Trades     : {len(outcomes)} | Wins: {len(wins)} "
        f"(Full 1:5+: {full5}) | WinRate: {win_rate:.1f}%"
    )
    print(
        f"Performance: Net = {equity:+.2f}R | PF = {profit_factor:.2f} "
        f"| MaxDD = {max_dd:.2f}R"
    )
    print(
        f"Consistency: Half-1 = {sum(rs[:half]):+.2f}R "
        f"| Half-2 = {sum(rs[half:]):+.2f}R"
    )
    print("\nLast 5 Trades:")
    for outcome in outcomes[-5:]:
        setup = outcome.setup
        print(
            f"  {setup.timestamp.isoformat()} | {setup.direction.value:5s} "
            f"| Entry={setup.entry_price:.3f} SL={setup.stop_loss:.3f} "
            f"TP={setup.take_profit_final:.3f} (RR {setup.rr_ratio}) "
            f"-> {outcome.status} ({outcome.realized_r:+.2f}R)"
        )

    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Backtest USOIL M5->H4 1:5+ Swing Strategy"
    )
    parser.add_argument("csv_path", type=Path, help="Path to USOIL M5 CSV export")
    parser.add_argument(
        "--skip-asian",
        action="store_true",
        help="Skip 00:00-06:59 UTC (06:00-12:59 BST)",
    )
    args = parser.parse_args()
    run_backtest(args.csv_path, skip_asian=args.skip_asian)
