"""Build the multi-timeframe JSON input expected by run_strategy_research.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trading_intelligence.market_data_bundle import (
    MarketDataBundleError,
    build_multi_timeframe_bundle,
)


def _mapping(value: str, *, label: str) -> tuple[str, str]:
    name, separator, item = value.partition("=")
    if not separator or not name.strip() or not item.strip():
        raise argparse.ArgumentTypeError(f"{label} must use NAME=VALUE syntax.")
    return name.strip(), item.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument(
        "--timeframe",
        action="append",
        required=True,
        metavar="NAME=IMPORT.json",
        help="Normalized output from import_mt5_history.py; repeat for each timeframe.",
    )
    parser.add_argument(
        "--interval",
        action="append",
        required=True,
        metavar="NAME=SECONDS",
        help="Candle interval in seconds; repeat for each timeframe.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        import_paths = dict(_mapping(item, label="--timeframe") for item in args.timeframe)
        intervals = {
            name: int(value)
            for name, value in (
                _mapping(item, label="--interval") for item in args.interval
            )
        }
        if len(import_paths) != len(args.timeframe) or len(intervals) != len(args.interval):
            raise MarketDataBundleError("Duplicate timeframe names are not allowed.")
        if set(import_paths) != set(intervals):
            raise MarketDataBundleError(
                "--timeframe and --interval must declare the same timeframe names."
            )
        imports = {
            timeframe: json.loads(path.read_text(encoding="utf-8"))
            for timeframe, path in import_paths.items()
        }
        bundle = build_multi_timeframe_bundle(
            imports,
            timeframe_seconds=intervals,
            symbol=args.symbol,
            source_id=args.source_id,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(bundle, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Built {len(bundle['candles_by_timeframe'])} timeframe(s) for "
        f"{bundle['symbol']} -> {args.output}"
    )
    for timeframe, report in bundle["data_quality"].items():
        print(
            f"  {timeframe}: {report['candle_count']} candles, "
            f"{report['gap_count']} gap(s)"
        )


if __name__ == "__main__":
    main()
