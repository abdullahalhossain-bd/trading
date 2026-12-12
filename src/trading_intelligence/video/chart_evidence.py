"""Content-addressed JSON evidence manifests for chart-vision runs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class ChartEvidenceError(ValueError):
    """Raised when chart evidence cannot be serialized or persisted."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def persist_chart_evidence(
    output_path: str,
    *,
    source_image_path: str,
    geometry: dict[str, Any],
    reconstruction: dict[str, Any] | None = None,
    mt5_verification: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically persist source hash, outputs, provenance, and verification state."""
    source = Path(source_image_path)
    destination = Path(output_path)
    if not source.is_file():
        raise ChartEvidenceError(f"Source chart image does not exist: {source_image_path}")
    if not isinstance(geometry, dict):
        raise ChartEvidenceError("Geometry evidence must be an object.")
    verified_count = (mt5_verification or {}).get("matched_count")
    candidate_count = (mt5_verification or {}).get("candidate_count")
    state = (
        "verified"
        if mt5_verification
        and mt5_verification.get("status") == "verified"
        and isinstance(candidate_count, int)
        and not isinstance(candidate_count, bool)
        and candidate_count > 0
        and verified_count == candidate_count
        else "needs_review"
    )
    manifest = {
        "schema_version": "1.0",
        "created_at": datetime.now(UTC).isoformat(),
        "source": {
            "filename": source.name,
            "sha256": _sha256_file(source),
            "size_bytes": source.stat().st_size,
        },
        "geometry": geometry,
        "reconstruction": reconstruction,
        "mt5_verification": mt5_verification,
        "provenance": provenance or {},
        "overall_status": state,
        "verification_policy": "only_explicit_verified_mt5_match_can_set_verified",
    }
    try:
        canonical = json.dumps(
            manifest,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        manifest["evidence_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        serialized = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ChartEvidenceError(f"Evidence contains non-JSON or non-finite values: {exc}") from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=destination.parent, delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
    except OSError as exc:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()
        raise ChartEvidenceError(f"Could not persist chart evidence: {exc}") from exc

    return manifest
