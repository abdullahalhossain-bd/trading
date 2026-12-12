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

If automatic terminal discovery fails (for example, when multiple MT5 installations exist), set the explicit executable path for the current PowerShell session before running the collector or backfill:

```powershell
$env:MT5_TERMINAL_PATH = "C:\\Program Files\\MetaTrader 5 EXNESS\\terminal64.exe"
```

The adapter passes this path to `MetaTrader5.initialize(path=...)`. The variable is session-scoped and does not contain account credentials.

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


## Persisting normalized candles

The follow-on persistence layer stores normalized MT5 candles in the configured SQLAlchemy database. Run migrations before using it:

```powershell
alembic upgrade head
```

The `market_candles` table is deduplicated by source, broker, exact symbol, timeframe and candle-open timestamp. Re-fetching a candle updates its OHLC/volume fields rather than creating a duplicate. Broker identity is stored separately so demo and real account feeds cannot collide. The repository is intentionally separate from the HTTP adapter; the next integration step is a supervised collector that polls closed bars, retries terminal reconnects, detects gaps and records collector health. No background polling is started implicitly by the API process.


## Opt-in collector and health history

After the candle and run-history migrations are present, start the collector explicitly from the project root on the Windows machine where the Exness MT5 terminal is logged in:

```powershell
alembic upgrade head
python scripts/collect_mt5_market_data.py --broker "Exness-Demo" --symbols "XAUUSDm,BTCUSDm" --timeframes "M5,M15" --count 500 --interval 60
```

Use `--once` to perform one cycle and exit. The process requests closed candles only, reconnects through the local terminal each cycle, upserts duplicates safely, and records success/partial/failure plus per-symbol/timeframe errors in `market_data_runs`. The API exposes `GET /api/v1/market-data/mt5/runs?limit=20` for recent collector health records.

This is an explicitly launched polling process, not an automatically spawned API background task. Keep it on the same Windows host as MT5; the Python MT5 integration does not directly control a Linux-hosted terminal. Polling at 60 seconds is a starting operational cadence, not a guarantee of tick-level capture. The collector currently stores closed bars, not every raw tick, and does not yet claim complete gap detection or real-time streaming. Compare stored candles against MT5 before using them in backtests.


## Raw tick persistence

Migration `0004_market_ticks` adds append-only `market_ticks` storage. The collector fetches an overlapping 120-second MT5 tick window per symbol on each polling cycle, then deduplicates observations using a SHA-256 fingerprint over the millisecond timestamp, quote fields, volumes and MT5 flags. The overlap is intentional: it reduces loss around process restarts and transient polling delays. Multiple distinct quote updates sharing the same millisecond are retained when their fields or flags differ.

Tick history requests are capped at 10,000 observations per symbol per cycle. This is not a guarantee of lossless tick streaming: a busy symbol can exceed the cap, and terminal/broker history availability is outside the collector's control. The persisted `volume` and `volume_real` retain MT5's source semantics; do not interpret OTC/CFD tick volume as centralized traded volume. The collector run details now include tick counts.


## Candle gap detection and historical reconciliation

Every collector cycle fetches an overlapping recent history window (the configured candle count, default 500) and upserts it by broker/symbol/timeframe/open timestamp. This is the historical reconciliation mechanism: revised or previously missed bars inside that overlap are refreshed from MT5. It does not backfill arbitrarily old gaps beyond the fetched window; increase the configured count or run a dedicated historical fetch for older ranges.

The endpoint `GET /api/v1/market-data/mt5/gaps/{symbol}?timeframe=M5&calendar=continuous&broker=Exness-Demo` reports missing expected bar-open timestamps from persisted closed candles. Supported calendars:
- `continuous`: every interval is expected (appropriate for continuously traded markets such as BTC, subject to the actual provider feed).
- `weekdays`: bars are expected Monday-Friday; weekends are excluded.
- `exness_xauusd`: an explicit XAUUSDm session approximation based on the Exness symbol specification observed for this account: Monday-Thursday 00:00-21:58 and 23:00-24:00 UTC; Friday 00:00-21:58 UTC; Saturday closed; Sunday from 23:01 UTC.

Use `calendar=exness_xauusd` only for the matching Exness XAUUSDm feed, for example `GET /api/v1/market-data/mt5/gaps/XAUUSDm?timeframe=M5&calendar=exness_xauusd&broker=Exness-MT5Trial14`. The schedule is a broker-specification snapshot, not a holiday calendar; confirm the current contract specification after broker schedule or daylight-saving changes. The detector reports candidate gaps only and never creates synthetic candles. Missing bars should be reconciled by re-fetching the overlapping MT5 history and upserting actual broker data.


## Bounded historical candle backfill

Use `scripts/backfill_mt5_candles.py` on the Windows machine with the Exness MT5 terminal open and logged in. The command fetches actual broker candles in bounded date batches and upserts them using the same broker/symbol/timeframe/open-time identity as the collector. Re-running an interval is safe and refreshes revised candle values; no synthetic bars are generated.

Example:

```powershell
python scripts/backfill_mt5_candles.py `
  --broker Exness-Demo `
  --symbols XAUUSDm,BTCUSDm `
  --timeframes M5,M15 `
  --start 2026-01-01T00:00:00Z `
  --end 2026-02-01T00:00:00Z `
  --batch-days 7
```

Both boundaries must be timezone-aware ISO-8601 values. Start is inclusive and end is exclusive. Keep the end at a completed-bar boundary; the script also filters out bars whose nominal timeframe has not elapsed yet. Batches are limited to 1–31 days (default 7) to avoid one unbounded history request. Failed symbol/timeframe batches are logged and cause a non-zero process exit after the remaining batches are attempted. The backfill supports M1 through W1 timeframes; monthly candles are not included because their duration is calendar-dependent.

This script is an explicitly launched historical repair tool. It does not run from the API, does not place trades, and does not alter risk settings. Actual history depth remains subject to MT5 terminal/broker availability and the terminal's chart-history settings.
