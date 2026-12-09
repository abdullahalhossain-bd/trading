"""Provider-independent market data ingestion adapters."""

from trading_intelligence.market_data.mt5 import MetaTrader5Adapter, MetaTrader5UnavailableError

__all__ = ["MetaTrader5Adapter", "MetaTrader5UnavailableError"]
