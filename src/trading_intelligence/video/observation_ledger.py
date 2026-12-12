from collections.abc import Iterable
from typing import Any

MAX_OBSERVATIONS = 100_000
_MODALITY_ORDER = {
    "speech": 0,
    "transcript_analysis": 1,
    "visual": 2,
    "ocr": 3,
}


def _timestamp(value: object, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer.")
    return value


def _record(
    *,
    modality: str,
    timestamp_ms: object,
    end_ms: object,
    source_id: object,
    evidence: dict[str, Any],
    quality: object = None,
) -> dict[str, Any]:
    start = _timestamp(timestamp_ms, "timestamp_ms")
    end = start if end_ms is None else _timestamp(end_ms, "end_ms")
    if end < start:
        raise ValueError("end_ms cannot be earlier than timestamp_ms.")
    if source_id is not None and not isinstance(source_id, str):
        raise ValueError("source_id must be a string or None.")
    return {
        "timestamp_ms": start,
        "end_ms": end,
        "timestamp_basis": evidence.get(
            "timestamp_basis",
            "transcript_media_time" if modality == "speech" else "video_playback_time",
        ),
        "modality": modality,
        "source_id": source_id,
        "quality": quality,
        "evidence": evidence,
        "evidence_status": "unverified_observation",
    }


def build_observation_ledger(
    *,
    visual_events: Iterable[dict[str, Any]] = (),
    ocr_observations: Iterable[dict[str, Any]] = (),
    speech_segments: Iterable[dict[str, Any]] = (),
    transcript_observations: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Merge timestamped video, OCR, speech and transcript evidence in playback order.

    Video timestamps are relative to the media timeline. They are not market
    timestamps. Every record preserves its source identifier and remains
    unverified until independently matched against chart/market evidence.
    """
    groups = (
        ("visual", visual_events),
        ("ocr", ocr_observations),
        ("speech", speech_segments),
        ("transcript_analysis", transcript_observations),
    )
    records: list[dict[str, Any]] = []
    for modality, items in groups:
        if not isinstance(items, Iterable):
            raise ValueError(f"{modality} observations must be iterable.")
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"Each {modality} observation must be a dictionary.")
            if modality == "speech":
                start = item.get("start_ms")
                end = item.get("end_ms")
            else:
                start = item.get("timestamp_ms")
                end = item.get("end_ms")
            evidence = dict(item)
            source_id = (
                item.get("source_id")
                or item.get("frame")
                or item.get("event_id")
                or item.get("segment_id")
            )
            if source_id is not None:
                source_id = str(source_id)
            quality = item.get("quality")
            if quality is None:
                quality = item.get("mean_word_confidence")
            records.append(
                _record(
                    modality=modality,
                    timestamp_ms=start,
                    end_ms=end,
                    source_id=source_id,
                    evidence=evidence,
                    quality=quality,
                )
            )
            if len(records) > MAX_OBSERVATIONS:
                raise ValueError(f"At most {MAX_OBSERVATIONS} observations can be merged.")

    records.sort(
        key=lambda record: (
            record["timestamp_ms"],
            _MODALITY_ORDER[record["modality"]],
            record["source_id"] or "",
        )
    )
    return {
        "schema_version": "video_observation_ledger_v1",
        "timeline_basis": "video_playback_time",
        "market_time_mapping": "not_established",
        "observation_count": len(records),
        "counts_by_modality": {
            modality: sum(record["modality"] == modality for record in records)
            for modality in _MODALITY_ORDER
        },
        "records": records,
        "interpretation_status": "unverified_multimodal_observations",
        "limitations": [
            "Playback timestamps are not market timestamps.",
            "OCR and speech recognition outputs may contain errors.",
            "Visual changes do not by themselves identify candles or trading actions.",
            "No record proves an order was placed or a trade was executed.",
            "Market-time alignment requires independently observed chart time anchors.",
        ],
    }
