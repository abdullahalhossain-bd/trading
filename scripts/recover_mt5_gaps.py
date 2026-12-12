from __future__ import annotations

import argparse
from datetime import UTC, datetime

from trading_intelligence.database.session import get_session_factory
from trading_intelligence.market_data.mt5 import MetaTrader5Adapter
from trading_intelligence.market_data.reliability import TIMEFRAME_SECONDS
from trading_intelligence.market_data.repository import MarketCandleRepository


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("Use an ISO-8601 timestamp with Z or UTC offset.")
    return parsed.astimezone(UTC)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recover explicitly identified MT5 candle gaps (read-only broker access)."
    )
    parser.add_argument("--broker", required=True)
    parser.add_argument("--symbols", default="XAUUSDm,BTCUSDm")
    parser.add_argument("--timeframes", default="M1,M5,M15,H1")
    parser.add_argument("--start", required=True, type=parse_utc, help="Inclusive gap start.")
    parser.add_argument("--end", required=True, type=parse_utc, help="Exclusive gap end.")
    args = parser.parse_args()
    if args.start >= args.end:
        raise SystemExit("--start must be earlier than --end.")
    symbols = [value.strip() for value in args.symbols.split(",") if value.strip()]
    timeframes = [value.strip().upper() for value in args.timeframes.split(",") if value.strip()]
    unsupported = sorted(set(timeframes) - TIMEFRAME_SECONDS.keys())
    if not symbols or not timeframes or unsupported:
        raise SystemExit(f"Invalid symbols/timeframes; unsupported={unsupported}")

    adapter = MetaTrader5Adapter()
    summary = []
    try:
        connection = adapter.connect()
        if connection["broker"] != args.broker:
            raise SystemExit(
                f"Connected server {connection['broker']!r} does not match "
                f"--broker {args.broker!r}; refusing recovery."
            )
        for symbol in symbols:
            for timeframe in timeframes:
                rows = adapter.candles_range(symbol, timeframe, args.start, args.end)
                interval = TIMEFRAME_SECONDS[timeframe]
                rows = [
                    row
                    for row in rows
                    if datetime.fromisoformat(row["timestamp"]).timestamp() + interval
                    <= datetime.now(UTC).timestamp()
                ]
                with get_session_factory()() as session:
                    saved = MarketCandleRepository(session, broker=args.broker).upsert_many(rows)
                summary.append(
                    {
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "fetched": len(rows),
                        "upserted": saved,
                        "start": args.start.isoformat(),
                        "end": args.end.isoformat(),
                    }
                )
    finally:
        adapter.close()
    print({"broker": args.broker, "read_only": True, "recovery": summary})


if __name__ == "__main__":
    main()
