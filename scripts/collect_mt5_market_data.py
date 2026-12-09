from __future__ import annotations

import argparse
import logging
import time

from trading_intelligence.database.session import get_session_factory
from trading_intelligence.market_data.collector import MT5MarketDataCollector

logger = logging.getLogger("mt5_collector")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Opt-in Exness MT5 closed-candle collector."
    )
    parser.add_argument("--broker", default="Exness-Demo")
    parser.add_argument("--symbols", default="XAUUSDm,BTCUSDm")
    parser.add_argument("--timeframes", default="M5,M15")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    if args.interval < 5:
        raise SystemExit("--interval must be at least 5 seconds.")
    collector = MT5MarketDataCollector(
        get_session_factory(),
        broker=args.broker,
        symbols=[item.strip() for item in args.symbols.split(",") if item.strip()],
        timeframes=[
            item.strip() for item in args.timeframes.split(",") if item.strip()
        ],
        candle_count=args.count,
    )
    while True:
        result = collector.run_once()
        logger.info(
            "collector status=%s candles=%s/%s errors=%s",
            result["status"],
            result["candles_upserted"],
            result["candles_received"],
            len(result["errors"]),
        )
        for error in result["errors"]:
            logger.warning("collector error: %s", error)
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
