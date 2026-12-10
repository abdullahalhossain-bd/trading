# Multi-timeframe market-data bundle

The strategy research CLI consumes one normalized bundle containing
candles_by_timeframe and timeframe_seconds. The MT5 CSV importer emits
one broker_ohlc_v1 file per export. Build the bundle between those steps:

```powershell
python scripts/import_mt5_history.py .\data\XAUUSD_M5.csv --broker-timezone "Etc/UTC" --output .\data\XAUUSD_M5.json
python scripts/import_mt5_history.py .\data\XAUUSD_H1.csv --broker-timezone "Etc/UTC" --output .\data\XAUUSD_H1.json

python scripts/build_market_bundle.py --symbol XAUUSD --source-id broker-demo-xauusd --timeframe M5=.\data\XAUUSD_M5.json --interval M5=300 --timeframe H1=.\data\XAUUSD_H1.json --interval H1=3600 --output .\data\XAUUSD_bundle.json

python scripts/run_strategy_research.py .\data\XAUUSD_bundle.json --symbol XAUUSD --source-id broker-demo-xauusd --as-of 2026-01-02T00:00:00Z --output .\data\strategy_research.json
```

Use the broker's verified IANA timezone, not the example above unless the
export is genuinely UTC. All input imports must declare the same broker
timezone and contain UTC-normalized, strictly increasing timestamps. The
builder audits interval gaps, preserves the original candles, and never
fills or synthesizes missing bars.

The builder cannot prove that two CSV exports belong to the same symbol,
broker server, account feed, or price basis. Keep symbol and source-id
accurate and independently verify feed provenance, DST rules, and whether
timestamps represent candle open times before research.

The gap audit deliberately reports gaps without classifying every gap as
missing data: weekends, holidays, and session closures can be expected.
