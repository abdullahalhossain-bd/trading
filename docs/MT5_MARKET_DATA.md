# MetaTrader 5 Market Data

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
- `GET /api/v1/market-data/mt5/{symbol}/candles?timeframe=M5&count=500`
- `GET /api/v1/market-data/mt5/{symbol}/tick`

Example symbols include `XAUUSD` and `BTCUSD`, but the broker's exact Market Watch spelling must be used. Supported timeframe keys include M1 through MN1. Candle endpoint returns closed bars by default; set `include_current=true` only when the forming candle is explicitly needed.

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


## Sampled raw quotes and candidate gap monitoring

The collector now samples the latest MT5 quote once per configured collection cycle and stores it in `market_ticks`, deduplicated by broker, exact symbol and MT5 millisecond timestamp. This is **sampled quote storage**, not a complete tick tape: a 60-second collector interval will not capture every market tick. For full tick history, a separate lower-level MT5 tick-history/backfill or terminal bridge is still required.

Candle timestamp jumps larger than 1.5 expected timeframe intervals are recorded in the run's `details.gaps` and counted in `gaps_detected`. These are deliberately classified as `candidate_gap_session_unaware`: weekends, broker maintenance and instrument trading sessions can produce legitimate gaps. Do not treat the count as confirmed data loss until a broker-session calendar and expected-bar schedule are applied.

The run health endpoint now includes `ticks_received`, `ticks_upserted` and `gaps_detected`. Apply all migrations with `alembic upgrade head` before launching the updated collector.
