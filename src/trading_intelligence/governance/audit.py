import hashlib
import json

from sqlalchemy import select
from sqlalchemy.orm import Session

from trading_intelligence.database.models.audit_log import AuditLog
from trading_intelligence.database.models.mixins import utc_now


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
        "occurred_at": occurred_at.isoformat(),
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
