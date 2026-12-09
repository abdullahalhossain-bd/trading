from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime, timedelta

from trading_intelligence.database.session import get_session_factory
from trading_intelligence.market_data.mt5 import MetaTrader5Adapter
from trading_intelligence.market_data.repository import MarketCandleRepository

logger = logging.getLogger("mt5_historical_backfill")

TIMEFRAME_SECONDS = {
    "M1": 60,
    "M2": 120,
    "M3": 180,
    "M4": 240,
    "M5": 300,
    "M6": 360,
    "M10": 600,
    "M12": 720,
    "M15": 900,
    "M20": 1200,
    "M30": 1800,
    "H1": 3600,
    "H2": 7200,
    "H3": 10800,
    "H4": 14400,
    "H6": 21600,
    "H8": 28800,
    "H12": 43200,
    "D1": 86400,
    "W1": 604800,
}


def _parse_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("Datetime must include a UTC offset or Z.")
    return parsed.astimezone(UTC)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill closed MT5 candles into the platform database."
    )
    parser.add_argument("--broker", required=True, help="Expected connected MT5 server name.")
    parser.add_argument("--symbols", default="XAUUSDm,BTCUSDm")
    parser.add_argument("--timeframes", default="M5,M15")
    parser.add_argument(
        "--start",
        required=True,
        type=_parse_datetime,
        help="Inclusive ISO-8601 datetime, e.g. 2026-01-01T00:00:00Z",
    )
    parser.add_argument(
        "--end",
        required=True,
        type=_parse_datetime,
        help="Exclusive ISO-8601 datetime; use a completed-bar boundary.",
    )
    parser.add_argument("--batch-days", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    if args.start >= args.end:
        raise SystemExit("--start must be earlier than --end.")
    if not 1 <= args.batch_days <= 31:
        raise SystemExit("--batch-days must be between 1 and 31.")

    symbols = [item.strip() for item in args.symbols.split(",") if item.strip()]
    timeframes = [item.strip().upper() for item in args.timeframes.split(",") if item.strip()]
    unsupported = sorted(set(timeframes) - TIMEFRAME_SECONDS.keys())
    if not symbols or not timeframes:
        raise SystemExit("At least one symbol and timeframe are required.")
    if unsupported:
        raise SystemExit(f"Unsupported backfill timeframes: {', '.join(unsupported)}")

    adapter = MetaTrader5Adapter()
    total_received = total_upserted = 0
    failures = []
    try:
        connection = adapter.connect()
        connected_broker = connection["broker"]
        if args.broker != connected_broker:
            raise SystemExit(
                f"--broker {args.broker!r} does not match connected MT5 server "
                f"{connected_broker!r}; refusing to persist candles."
            )
        cursor = args.start
        while cursor < args.end:
            batch_end = min(cursor + timedelta(days=args.batch_days), args.end)
            for symbol in symbols:
                for timeframe in timeframes:
                    try:
                        candles = adapter.candles_range(symbol, timeframe, cursor, batch_end)
                        # MT5 can include the still-forming bar when end is near now.
                        interval = timedelta(seconds=TIMEFRAME_SECONDS[timeframe])
                        now = datetime.now(UTC)
                        candles = [
                            candle
                            for candle in candles
                            if datetime.fromisoformat(candle["timestamp"]) + interval <= now
                        ]
                        with get_session_factory()() as session:
                            inserted = MarketCandleRepository(
                                session, broker=args.broker
                            ).upsert_many(candles)
                        total_received += len(candles)
                        total_upserted += inserted
                        logger.info(
                            "backfill %s %s %s..%s received=%s upserted=%s",
                            symbol,
                            timeframe,
                            cursor.isoformat(),
                            batch_end.isoformat(),
                            len(candles),
                            inserted,
                        )
                    except Exception as exc:
                        failures.append(
                            {
                                "symbol": symbol,
                                "timeframe": timeframe,
                                "start": cursor.isoformat(),
                                "end": batch_end.isoformat(),
                                "error": str(exc),
                            }
                        )
                        logger.exception("backfill batch failed")
            cursor = batch_end
    finally:
        adapter.close()

    logger.info(
        "backfill finished received=%s upserted=%s failures=%s",
        total_received,
        total_upserted,
        len(failures),
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
