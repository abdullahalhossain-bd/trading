"""Run multi-timeframe market-structure research from a normalized JSON candle bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from trading_intelligence.strategy_research_pipeline import build_strategy_research_package


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_json", type=Path)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--as-of", required=True, help="Timezone-aware ISO-8601 timestamp")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--left-bars", type=int, default=2)
    parser.add_argument("--right-bars", type=int, default=2)
    args = parser.parse_args()

    bundle = json.loads(args.input_json.read_text(encoding="utf-8"))
    result = build_strategy_research_package(
        bundle["candles_by_timeframe"],
        timeframe_seconds=bundle["timeframe_seconds"],
        as_of_timestamp=args.as_of,
        symbol=args.symbol,
        source_id=args.source_id,
        left_bars=args.left_bars,
        right_bars=args.right_bars,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Built {result['hypothesis_count']} research hypotheses "
        f"for {args.symbol} -> {args.output}"
    )


if __name__ == "__main__":
    main()
