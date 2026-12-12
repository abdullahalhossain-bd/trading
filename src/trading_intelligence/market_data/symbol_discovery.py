"""Read-only MT5 symbol discovery with explicit broker-symbol provenance."""

from __future__ import annotations

from typing import Any


def discover_symbols(mt5: Any, query: str, *, limit: int = 100) -> list[dict[str, Any]]:
    """Find broker-exposed symbols matching a base name; never guess a suffix."""
    normalized = query.strip().upper()
    if not normalized or len(normalized) > 32:
        raise ValueError("query must contain 1-32 non-whitespace characters.")
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500.")

    rows = mt5.symbols_get(group=f"*{normalized}*")
    if rows is None:
        raise RuntimeError(f"MT5 symbol discovery failed: {mt5.last_error()}")

    matches: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in rows:
        name = str(getattr(item, "name", "") or "")
        if not name or normalized not in name.upper() or name in seen:
            continue
        seen.add(name)
        matches.append(
            {
                "name": name,
                "description": str(getattr(item, "description", "") or ""),
                "path": str(getattr(item, "path", "") or ""),
                "currency_base": str(getattr(item, "currency_base", "") or ""),
                "currency_profit": str(getattr(item, "currency_profit", "") or ""),
                "digits": int(getattr(item, "digits", 0) or 0),
                "point": float(getattr(item, "point", 0.0) or 0.0),
                "trade_mode": int(getattr(item, "trade_mode", 0) or 0),
                "visible": bool(getattr(item, "visible", False)),
                "trade_contract_size": float(
                    getattr(item, "trade_contract_size", 0.0) or 0.0
                ),
                "volume_min": float(getattr(item, "volume_min", 0.0) or 0.0),
                "volume_max": float(getattr(item, "volume_max", 0.0) or 0.0),
                "volume_step": float(getattr(item, "volume_step", 0.0) or 0.0),
            }
        )
    matches.sort(key=lambda row: (row["name"].upper() != normalized, row["name"].upper()))
    return matches[:limit]
