"""Backward-compatible exports for premium/discount and OTE helpers."""

from trading_intelligence.market_structure.premium_discount_ote import (
    DealingRangeLevels,
    PriceZoneEvaluation,
    compute_dealing_range,
    evaluate_price_in_dealing_range,
    is_trade_aligned_with_premium_discount,
)

__all__ = [
    "DealingRangeLevels",
    "PriceZoneEvaluation",
    "compute_dealing_range",
    "evaluate_price_in_dealing_range",
    "is_trade_aligned_with_premium_discount",
]
