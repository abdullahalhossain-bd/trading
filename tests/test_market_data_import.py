import pytest

from trading_intelligence.market_data_import import (
    MarketDataImportError,
    import_mt5_ohlc_csv,
)


def test_import_mt5_tab_export_and_convert_broker_timezone_to_utc(tmp_path):
    path = tmp_path / "rates.csv"
    path.write_text(
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\n"
        "2026.01.01\t09:00:00\t100\t102\t99\t101\t12\n"
        "2026.01.01\t09:01:00\t101\t103\t100\t102\t15\n",
        encoding="utf-8",
    )
    result = import_mt5_ohlc_csv(
        path, broker_timezone="Asia/Dhaka", datetime_format="%Y.%m.%d %H:%M:%S"
    )
    assert result["candle_count"] == 2
    assert result["candles"][0]["timestamp"] == "2026-01-01T03:00:00Z"
    assert result["candles"][1]["volume"] == 15


def test_import_rejects_duplicate_or_non_monotonic_timestamps(tmp_path):
    path = tmp_path / "rates.csv"
    path.write_text(
        "timestamp,open,high,low,close\n"
        "2026-01-01T00:00:00Z,1,2,0,1\n"
        "2026-01-01T00:00:00Z,1,2,0,1\n",
        encoding="utf-8",
    )
    with pytest.raises(MarketDataImportError, match="strictly increasing"):
        import_mt5_ohlc_csv(path, broker_timezone="UTC")


def test_import_rejects_invalid_timezone_and_bad_ohlc(tmp_path):
    path = tmp_path / "rates.csv"
    path.write_text(
        "timestamp,open,high,low,close\n"
        "2026-01-01T00:00:00Z,1,0,0,1\n"
        "2026-01-01T00:01:00Z,1,2,0,1\n",
        encoding="utf-8",
    )
    with pytest.raises(MarketDataImportError, match="timezone"):
        import_mt5_ohlc_csv(path, broker_timezone="Not/A_Timezone")
    with pytest.raises(MarketDataImportError, match="Inconsistent high"):
        import_mt5_ohlc_csv(path, broker_timezone="UTC")
