from datetime import UTC, datetime
from types import SimpleNamespace

from trading_intelligence.market_data.mt5 import MetaTrader5Adapter


def test_adapter_fetches_recent_ticks_as_utc_records():
    adapter = MetaTrader5Adapter.__new__(MetaTrader5Adapter)
    fake = SimpleNamespace(
        COPY_TICKS_ALL=0,
        symbol_info=lambda symbol: SimpleNamespace(visible=True),
        copy_ticks_from=lambda symbol, start, count, flags: [
            {
                "time_msc": 1796803200123,
                "bid": 4201.0,
                "ask": 4201.2,
                "last": 4201.1,
                "volume": 2.0,
                "volume_real": 0.0,
                "flags": 6,
            }
        ],
    )
    adapter._mt5 = fake
    adapter._connected = True

    ticks = adapter.ticks("XAUUSDm", lookback_seconds=120)

    assert len(ticks) == 1
    assert ticks[0]["timestamp_ms"] == 1796803200123
    assert ticks[0]["bid"] == 4201.0
    assert ticks[0]["flags"] == 6
    assert datetime.fromisoformat(ticks[0]["timestamp"]).tzinfo == UTC
