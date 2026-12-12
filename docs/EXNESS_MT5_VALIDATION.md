# Exness MT5 symbol discovery

The platform already has a local Windows MT5 adapter, closed-candle collector,
tick persistence, historical backfill and candle gap reporting. This phase adds
a read-only discovery step so the collector never assumes that Exness exposes
the unsuffixed XAUUSD/BTCUSD names or a guessed suffix.

## Preconditions

1. Start the Exness MT5 desktop terminal on the Windows machine.
2. Sign in to the intended Exness account (demo or real).
3. Ensure XAUUSD and BTCUSD instruments are available in Market Watch.
4. Install the project extras: pip install -e ".[dev,video,mt5]".
5. Start the local API bound to 127.0.0.1.

The discovery endpoint verifies that the connected MT5 server name contains
"Exness". It returns exact symbol names and broker-reported contract metadata.
It does not log in, place orders, change account settings or expose credentials.

## Discover exact symbols

PowerShell:

    Invoke-RestMethod "http://127.0.0.1:8000/api/v1/market-data/mt5/symbols/search?query=XAUUSD"
    Invoke-RestMethod "http://127.0.0.1:8000/api/v1/market-data/mt5/symbols/search?query=BTCUSD"
    Invoke-RestMethod "http://127.0.0.1:8000/api/v1/market-data/mt5/timeframes"

Use the exact symbols[].name returned by the terminal. A result may be
XAUUSD, XAUUSDm, or another broker-specific name. Zero results means the
instrument is not exposed under that query on the connected terminal; do not
silently fall back to a guessed name.

## Next: collect verified closed bars

After discovery, explicitly choose the returned symbol names and one or more
timeframes. The timeframe is intentionally not fixed: the adapter supports
M1, M2, M3, M4, M5, M6, M10, M12, M15, M20, M30, H1, H2, H3, H4, H6, H8,
H12, D1, W1 and MN1 for point-in-time candle retrieval. Historical backfill
currently supports M1 through W1.

Example only (replace the broker server and symbols with the exact values
returned by your terminal):

    python scripts/collect_mt5_market_data.py --broker "Exness-Demo" --symbols "XAUUSDm,BTCUSDm" --timeframes "M1,M5,M15,H1" --count 500 --once

Do not copy the example symbol suffix unless discovery returned it. Use the
exact connected server string shown by /status as the --broker value.
Collector/backfill operations remain explicitly launched and read-only.

## Validation boundary

Synthetic adapter tests validate parsing and fail-closed behavior only. Real
acceptance requires the user's Exness terminal, actual broker history, and a
TradingView recording with manually reviewed chart-clock anchors. The collector
must be run locally; a hosted CI runner cannot access the user's desktop MT5
terminal or account history.
