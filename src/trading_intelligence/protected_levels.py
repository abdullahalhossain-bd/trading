"""Backward-compatible exports for protected-level analysis."""

from trading_intelligence.market_structure.protected_levels import (
    ProtectedLevel,
    TrendShiftEvent,
    analyze_protected_levels,
)

__all__ = ["ProtectedLevel", "TrendShiftEvent", "analyze_protected_levels"]
