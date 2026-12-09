"""Import an MT5/broker OHLC CSV export into normalized UTC JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from trading_intelligence.market_data_import import import_mt5_ohlc_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument(
        "--broker-timezone", required=True, help="IANA timezone, e.g. Asia/Dubai"
    )
    parser.add_argument(
        "--datetime-format",
        default=None,
        help="Optional strptime format, e.g. %%Y.%%m.%%d %%H:%%M:%%S",
    )
    parser.add_argument("--delimiter", choices=[",", "\\t"], default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    delimiter = "\\t" if args.delimiter == "\\t" else args.delimiter
    result = import_mt5_ohlc_csv(
        args.csv_path,
        broker_timezone=args.broker_timezone,
        datetime_format=args.datetime_format,
        delimiter=delimiter,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\\n",
        encoding="utf-8",
    )
    print(f"Imported {result['candle_count']} candles -> {args.output}")


if __name__ == "__main__":
    main()
