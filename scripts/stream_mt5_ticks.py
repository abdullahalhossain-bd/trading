from __future__ import annotations

import argparse
import logging
import time

from trading_intelligence.database.session import get_session_factory
from trading_intelligence.market_data.mt5 import MetaTrader5Adapter
from trading_intelligence.market_data.tick_repository import MarketTickRepository

logger = logging.getLogger("mt5_tick_stream")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuously poll and persist overlapping MT5 tick windows."
    )
    parser.add_argument("--broker", required=True, help="Exact expected MT5 server name.")
    parser.add_argument("--symbols", default="XAUUSDm,BTCUSDm")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--max-backoff", type=float, default=60.0)
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    if args.interval < 0.25 or args.max_backoff < args.interval:
        raise SystemExit("Require interval >= 0.25s and max-backoff >= interval.")
    symbols = [value.strip() for value in args.symbols.split(",") if value.strip()]
    if not symbols:
        raise SystemExit("At least one symbol is required.")

    delay = args.interval
    while True:
        adapter = None
        try:
            adapter = MetaTrader5Adapter()
            connection = adapter.connect()
            if connection["broker"] != args.broker:
                raise RuntimeError(
                    f"Connected server {connection['broker']!r} does not match "
                    f"expected server {args.broker!r}."
                )
            received = inserted = 0
            lookback = min(3600, max(120, int(args.interval * 3)))
            with get_session_factory()() as session:
                repository = MarketTickRepository(session, broker=args.broker)
                for symbol in symbols:
                    ticks = adapter.ticks(symbol, lookback_seconds=lookback)
                    received += len(ticks)
                    inserted += repository.upsert_many(ticks)
            logger.info(
                "tick stream connected=%s received=%d inserted=%d",
                connection["connected"],
                received,
                inserted,
            )
            delay = args.interval
            if args.once:
                break
            time.sleep(args.interval)
        except KeyboardInterrupt:
            break
        except Exception:
            logger.exception("tick poll failed; reconnecting after %.2fs", delay)
            if args.once:
                raise
            time.sleep(delay)
            delay = min(args.max_backoff, max(args.interval, delay * 2))
        finally:
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    logger.exception("MT5 shutdown failed")


if __name__ == "__main__":
    main()
