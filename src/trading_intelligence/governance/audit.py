import hashlib
import json
from datetime import timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from trading_intelligence.database.models.audit_log import AuditLog
from trading_intelligence.database.models.mixins import utc_now


def _canonical_timestamp(value) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).replace(tzinfo=None).isoformat(timespec="microseconds")


def append_audit(
    session: Session,
    *,
    actor: str,
    action: str,
    entity_type: str,
    entity_id: int | str | None,
    details: dict | None = None,
) -> AuditLog:
    """Append a hash-linked audit event inside the caller's transaction."""
    previous = session.scalar(select(AuditLog).order_by(AuditLog.id.desc()).limit(1))
    previous_hash = previous.record_hash if previous else None
    occurred_at = utc_now()
    normalized_details = details or {}
    payload = {
        "actor": actor,
        "action": action,
        "entity_type": entity_type,
        "entity_id": str(entity_id) if entity_id is not None else None,
        "details": normalized_details,
        "occurred_at": _canonical_timestamp(occurred_at),
        "previous_hash": previous_hash,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    record_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    entry = AuditLog(
        occurred_at=occurred_at,
        actor=actor,
        action=action,
        entity_type=entity_type,
        entity_id=payload["entity_id"],
        details=normalized_details,
        previous_hash=previous_hash,
        record_hash=record_hash,
    )
    session.add(entry)
    return entry



def verify_audit_chain(session: Session) -> dict:
    """Recompute every record hash and previous-hash link in insertion order."""
    rows = list(session.scalars(select(AuditLog).order_by(AuditLog.id)).all())
    expected_previous = None

    for row in rows:
        payload = {
            "actor": row.actor,
            "action": row.action,
            "entity_type": row.entity_type,
            "entity_id": row.entity_id,
            "details": row.details or {},
            "occurred_at": _canonical_timestamp(row.occurred_at),
            "previous_hash": expected_previous,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        expected_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if row.previous_hash != expected_previous or row.record_hash != expected_hash:
            return {
                "valid": False,
                "records_checked": row.id,
                "first_invalid_id": row.id,
            }
        expected_previous = row.record_hash

    return {"valid": True, "records_checked": len(rows), "first_invalid_id": None}
