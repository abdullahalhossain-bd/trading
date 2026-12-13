"""Run the offline Quant Research Orchestrator from a JSON research bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from trading_intelligence.quant_research_orchestrator import run_quant_research_orchestration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_json", type=Path, help="Input research bundle JSON")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-feature-rows", action="store_true")
    parser.add_argument(
        "--market-time-verified",
        action="store_true",
        help="Only use when an upstream Exness/MT5 clock matcher has verified the anchor.",
    )
    args = parser.parse_args()

    bundle = json.loads(args.input_json.read_text(encoding="utf-8"))
    result = run_quant_research_orchestration(
        bundle["candles_by_timeframe"],
        timeframe_seconds=bundle["timeframe_seconds"],
        execution_timeframe=bundle.get("execution_timeframe", "M1"),
        as_of_timestamp=bundle["as_of_timestamp"],
        symbol=bundle["symbol"],
        source_id=bundle["source_id"],
        candidates=bundle["candidates"],
        market_time_verified=args.market_time_verified,
        cost_scenarios=bundle.get("cost_scenarios"),
        folds=bundle.get("folds", 3),
        quantity=bundle.get("quantity", 1.0),
        spread_bps=bundle.get("spread_bps", 0.0),
        slippage_bps=bundle.get("slippage_bps", 0.0),
        commission_bps=bundle.get("commission_bps", 0.0),
        bootstrap_runs=bundle.get("bootstrap_runs", 1000),
        block_size=bundle.get("block_size", 1),
        seed=bundle.get("seed", 42),
        minimum_oos_trades=bundle.get("minimum_oos_trades", 30),
        include_feature_rows=args.include_feature_rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Research run completed for {result['experiment']['symbol']}; "
        f"{result['experiment']['execution_timeframe']} -> {args.output}"
    )


if __name__ == "__main__":
    main()
