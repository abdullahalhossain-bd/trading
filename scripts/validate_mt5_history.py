from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

from trading_intelligence.market_data.mt5 import MetaTrader5Adapter
from trading_intelligence.market_data.reliability import validate_candles

DEFAULT_SYMBOLS = "XAUUSDm,BTCUSDm"
DEFAULT_TIMEFRAMES = "M1,M5,M15,H1"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only Exness MT5 historical candle quality audit."
    )
    parser.add_argument(
        "--broker",
        required=True,
        help="Expected connected MT5 server.",
    )
    parser.add_argument("--symbols", default=DEFAULT_SYMBOLS)
    parser.add_argument("--timeframes", default=DEFAULT_TIMEFRAMES)
    parser.add_argument("--count", type=int, default=500)

    args = parser.parse_args()

    if not 1 <= args.count <= 5000:
        raise SystemExit("--count must be between 1 and 5000.")

    symbols = [value.strip() for value in args.symbols.split(",") if value.strip()]
    timeframes = [value.strip().upper() for value in args.timeframes.split(",") if value.strip()]

    if not symbols or not timeframes:
        raise SystemExit("At least one symbol and timeframe is required.")

    adapter = MetaTrader5Adapter()
    reports = []

    try:
        connection = adapter.connect()

        if connection["broker"] != args.broker:
            raise SystemExit(
                f"Connected server {connection['broker']!r} does not match "
                f"--broker {args.broker!r}."
            )

        for symbol in symbols:
            for timeframe in timeframes:
                candles = adapter.candles(
                    symbol,
                    timeframe,
                    args.count,
                    include_current=False,
                )

                report = validate_candles(
                    candles,
                    timeframe=timeframe,
                    requested_count=args.count,
                )

                reports.append(
                    {
                        "symbol": symbol,
                        **report,
                    }
                )

    finally:
        adapter.close()

    output = {
        "generated_at": datetime.now(UTC).isoformat(),
        "broker": args.broker,
        "read_only": True,
        "requested_count_per_series": args.count,
        "series": reports,
        "overall_status": (
            "success"
            if reports and all(item["status"] == "valid" for item in reports)
            else "needs_attention"
        ),
    }

    print(json.dumps(output, indent=2))

    if output["overall_status"] != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
