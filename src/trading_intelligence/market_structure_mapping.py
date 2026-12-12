from __future__ import annotations

from typing import Any


def build_market_structure_map(
    candles: list[dict[str, Any]],
    pivots: list[dict[str, Any]],
    structure_breaks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a chronological, source-linked map from existing pivots and break events.

    This is a presentation/association layer only. It never detects or reclassifies BOS.
    """
    pivot_by_index: dict[int, dict[str, Any]] = {}
    nodes: list[dict[str, Any]] = []
    for pivot in pivots:
        pivot_index = pivot["pivot_index"]
        pivot_id = f"pivot:{pivot['pivot_type']}:{pivot_index}"
        pivot_by_index[pivot_index] = pivot
        nodes.append(
            {
                "id": pivot_id,
                "node_type": "swing_pivot",
                "pivot_type": pivot["pivot_type"],
                "label": pivot["label"],
                "index": pivot_index,
                "timestamp": pivot["pivot_timestamp"],
                "price": pivot["price"],
                "available_at_index": pivot["confirmed_at_index"],
                "available_at_timestamp": pivot["confirmation_timestamp"],
                "confirmation_delay_bars": pivot["confirmation_delay_bars"],
            }
        )

    legs: list[dict[str, Any]] = []
    ordered_pivots = sorted(pivots, key=lambda item: (item["pivot_index"], item["pivot_type"]))
    for previous, current in zip(ordered_pivots, ordered_pivots[1:], strict=False):
        price_delta = current["price"] - previous["price"]
        legs.append(
            {
                "from_pivot_id": (
                    f"pivot:{previous['pivot_type']}:{previous['pivot_index']}"
                ),
                "to_pivot_id": f"pivot:{current['pivot_type']}:{current['pivot_index']}",
                "from_index": previous["pivot_index"],
                "to_index": current["pivot_index"],
                "from_price": previous["price"],
                "to_price": current["price"],
                "price_delta": price_delta,
                "direction": (
                    "up" if price_delta > 0 else "down" if price_delta < 0 else "flat"
                ),
                "structure_label": current["label"],
                "interpretation_status": "ohlc_derived_unverified",
            }
        )

    break_links: list[dict[str, Any]] = []
    for ordinal, event in enumerate(structure_breaks, start=1):
        pivot_index = event.get("pivot_index")
        source_pivot = pivot_by_index.get(pivot_index) if pivot_index is not None else None
        break_index = event["break_index"]
        break_id = f'break:{event["event_type"]}:{break_index}:{ordinal}'
        link = {
            "id": break_id,
            "event_type": event["event_type"],
            "direction": event["direction"],
            "break_index": break_index,
            "break_timestamp": event["break_timestamp"],
            "broken_level": event.get("broken_level"),
            "break_basis": event.get("break_basis"),
            "status": event["status"],
            "source_pivot_id": (
                f'pivot:{source_pivot["pivot_type"]}:{source_pivot["pivot_index"]}'
                if source_pivot is not None
                else None
            ),
            "source_pivot_index": pivot_index,
            "source_pivot_timestamp": event.get("pivot_timestamp"),
            "source_pivot_confirmation_timestamp": event.get(
                "pivot_confirmation_timestamp"
            ),
            "bars_after_pivot_confirmation": event.get("bars_after_pivot_confirmation"),
            "interpretation_status": event["interpretation_status"],
        }
        break_links.append(link)
        nodes.append(
            {
                "id": break_id,
                "node_type": "structure_break",
                "label": event["event_type"],
                "direction": event["direction"],
                "index": break_index,
                "timestamp": event["break_timestamp"],
                "price": event.get("broken_level"),
                "source_pivot_id": link["source_pivot_id"],
                "interpretation_status": event["interpretation_status"],
            }
        )

    nodes.sort(key=lambda item: (item["index"], item["node_type"], item["id"]))
    return {
        "schema_version": "market_structure_map_v1",
        "mapping_only": True,
        "bos_detection_modified": False,
        "candle_count": len(candles),
        "nodes": nodes,
        "swing_legs": legs,
        "structure_break_links": break_links,
        "summary": {
            "pivot_node_count": len(pivots),
            "swing_leg_count": len(legs),
            "BOS_count": sum(item["event_type"] == "BOS" for item in structure_breaks),
            "CHoCH_count": sum(item["event_type"] == "CHoCH" for item in structure_breaks),
            "unlinked_break_count": sum(
                item["source_pivot_id"] is None for item in break_links
            ),
        },
        "limitations": [
            (
                "Pivot nodes are drawn at their extreme candle but become knowable only "
                "at their confirmation timestamp."
            ),
            (
                "Break links reuse the supplied detector events and do not independently "
                "classify BOS or CHoCH."
            ),
            (
                "Swing legs connect consecutive detected pivots; they are structural map "
                "edges, not validated impulse/correction waves."
            ),
            "OHLC-derived mappings are unverified observations, not trade signals.",
        ],
    }
