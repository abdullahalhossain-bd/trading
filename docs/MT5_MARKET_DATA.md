# MetaTrader 5 Market Data

## Initial broker profile: Exness demo

The initial requested demo symbols are `XAUUSDm` and `BTCUSDm` (base market names XAUUSD and BTCUSD with the reported `m` suffix). The adapter exposes `GET /api/v1/market-data/mt5/symbols` to check whether these exact names exist in the currently connected Exness terminal and to report digits/point metadata. This endpoint is authoritative for the active terminal session. If either is unavailable, inspect Market Watch and update the configured symbol mapping; do not silently fall back to a similarly named instrument.

## Decision

Use the user's locally installed MetaTrader 5 terminal as the initial market-data provider. Retrieve OHLC candles and bid/ask ticks from the terminal API; do not infer historical OHLC from screenshots or OCR. Keep provider-specific code behind the market-data adapter so another provider can be added without changing strategy, backtest, or risk modules.

The MT5 Python integration is a local Windows integration. The official `MetaTrader5` Python package communicates with a running desktop terminal and normally uses the terminal's currently authenticated trading account. It is not a portable Linux/cloud feed. A future cloud deployment should use a dedicated MT5 Expert Advisor bridge or a separately operated Windows terminal/VPS, not install this adapter in a Linux web worker.

## Data semantics

- Candle fields: UTC open timestamp, OHLC, tick volume, spread, real volume, symbol and timeframe.
- Closed candles are the default (`start_pos=1`) so a forming bar is not accidentally used as historical truth.
- `include_current=true` explicitly includes the currently forming bar.
- Tick endpoint returns bid, ask, last, volume and UTC millisecond timestamp.
- Broker symbol names are exact. Brokers may expose names such as `XAUUSD.a`, `XAUUSDm`, or other suffixes; query the exact Market Watch symbol.
- MT5 tick volume is the number of quote updates, not centralized exchange volume. Real volume may be zero or unavailable for OTC/CFD symbols.
- Historical depth depends on broker history and the terminal's "Max. bars in chart" setting. Returned count can be smaller than requested.
- Broker server time is converted from MT5 epoch timestamps to UTC. Store the original source and broker symbol with every observation.

## Local setup (Windows PowerShell)

Install the official desktop terminal, sign in to the intended broker account, and make sure the required symbols are visible in Market Watch. Then install the optional Python dependency:

```powershell
pip install -e ".[dev,video,mt5]"
```

Keep the API bound to `127.0.0.1`. Do not put MT5 account passwords in source code or commit them to `.env`; this adapter uses the already authenticated local terminal session.

## API

- `GET /api/v1/market-data/mt5/status`
- `GET /api/v1/market-data/mt5/symbols` (checks expected Exness demo symbols `XAUUSDm` and `BTCUSDm`)
- `GET /api/v1/market-data/mt5/{symbol}/candles?timeframe=M5&count=500`
- `GET /api/v1/market-data/mt5/{symbol}/tick`

For the initial Exness demo profile use `XAUUSDm` and `BTCUSDm` only after `/symbols` confirms they are present. Always use the exact broker symbol returned by Market Watch. Supported timeframe keys include M1 through MN1. Candle endpoint returns closed bars by default; set `include_current=true` only when the forming candle is explicitly needed.

## Operational next steps

1. Verify the actual broker's XAUUSD and BTCUSD symbol spellings and contract specifications.
2. Test historical bars and live ticks on the user's Windows machine.
3. Add a persistent candle/tick store with deduplication, reconnect handling and gap detection.
4. Add a polling/streaming worker that writes normalized data and health metrics.
5. Validate bar boundaries and prices against MT5 terminal charts before using candles in backtests.
6. Keep demo/live order execution out of this data-only integration until separately reviewed and approved.
