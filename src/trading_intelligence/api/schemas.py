from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class TraderCreate(BaseModel):
    display_name: str = Field(min_length=1, max_length=160)
    channel_url: str | None = Field(default=None, max_length=2048)
    description: str | None = None
    status: str = Field(default="candidate", max_length=32)


class TraderRead(ORMModel):
    id: int
    display_name: str
    channel_url: str | None
    description: str | None
    status: str
    is_primary: bool
    created_at: datetime
    updated_at: datetime


class TraderUpdate(BaseModel):
    display_name: str | None = Field(default=None, min_length=1, max_length=160)
    channel_url: str | None = Field(default=None, max_length=2048)
    description: str | None = None
    status: str | None = Field(default=None, max_length=32)


class VideoSourceCreate(BaseModel):
    source_type: str = Field(min_length=1, max_length=32)
    source_uri: str = Field(min_length=1, max_length=2048)
    title: str | None = Field(default=None, max_length=512)
    metadata: dict = Field(default_factory=dict)


class VideoSourceRead(ORMModel):
    id: int
    source_type: str
    source_uri: str
    title: str | None
    status: str
    metadata_json: dict
    created_at: datetime
    updated_at: datetime


class VideoURLIngestRequest(BaseModel):
    url: str = Field(min_length=12, max_length=2048)


class VideoCreate(BaseModel):
    source_id: int
    trader_id: int | None = None
    external_id: str | None = Field(default=None, max_length=512)
    title: str = Field(min_length=1, max_length=512)
    duration_ms: int | None = Field(default=None, ge=0)
    recorded_at: datetime | None = None
    storage_uri: str | None = Field(default=None, max_length=2048)
    sha256: str | None = Field(default=None, min_length=64, max_length=64)
    language: str | None = Field(default=None, max_length=16)
    metadata: dict = Field(default_factory=dict)


class VideoRead(ORMModel):
    id: int
    source_id: int
    trader_id: int | None
    external_id: str | None
    title: str
    duration_ms: int | None
    recorded_at: datetime | None
    status: str
    storage_uri: str | None
    sha256: str | None
    language: str | None
    metadata_json: dict
    created_at: datetime
    updated_at: datetime


class EvidenceCreate(BaseModel):
    video_id: int
    video_event_id: int | None = None
    evidence_type: str = Field(min_length=1, max_length=64)
    source_timestamp_ms: int | None = Field(default=None, ge=0)
    content_text: str | None = None
    artifact_uri: str | None = Field(default=None, max_length=2048)
    sha256: str | None = Field(default=None, min_length=64, max_length=64)
    confidence: float | None = Field(default=None, ge=0, le=1)
    provenance: dict = Field(default_factory=dict)


class EvidenceRead(ORMModel):
    id: int
    video_id: int
    video_event_id: int | None
    evidence_type: str
    source_timestamp_ms: int | None
    content_text: str | None
    artifact_uri: str | None
    sha256: str | None
    confidence: float | None
    verification_status: str
    provenance: dict
    created_at: datetime
    updated_at: datetime


class StrategyCreate(BaseModel):
    trader_id: int
    name: str = Field(min_length=1, max_length=200)
    market: str = Field(min_length=1, max_length=32)
    timeframe: str | None = Field(default=None, max_length=16)
    strategy_type: str | None = Field(default=None, max_length=64)
    description: str | None = None


class StrategyRead(ORMModel):
    id: int
    trader_id: int
    name: str
    market: str
    timeframe: str | None
    strategy_type: str | None
    status: str
    description: str | None
    created_at: datetime
    updated_at: datetime


class StrategyVersionCreate(BaseModel):
    version_number: int = Field(ge=1)
    version_kind: str = Field(default="original", max_length=32)
    rules: dict = Field(default_factory=dict)
    change_summary: str | None = None
    evidence_summary: dict = Field(default_factory=dict)


class StrategyVersionRead(ORMModel):
    id: int
    strategy_id: int
    version_number: int
    version_kind: str
    status: str
    rules: dict
    change_summary: str | None
    evidence_summary: dict
    created_at: datetime
    updated_at: datetime


class StrategyVersionReview(BaseModel):
    decision: Literal["approved", "rejected", "revoked"]
    reviewer: str = Field(min_length=1, max_length=160)
    rationale: str = Field(min_length=8, max_length=4000)


class ZoneEvidenceReviewRequest(BaseModel):
    decision: Literal["approved", "rejected", "corrected"]
    rationale: str = Field(min_length=8, max_length=4000)
    correction: dict = Field(default_factory=dict)


class VideoEventCreate(BaseModel):
    video_id: int
    event_type: str = Field(min_length=1, max_length=64)
    timestamp_ms: int = Field(ge=0)
    end_timestamp_ms: int | None = Field(default=None, ge=0)
    description: str | None = None
    payload: dict = Field(default_factory=dict)
    confidence: float | None = Field(default=None, ge=0, le=1)


class VideoEventRead(ORMModel):
    id: int
    video_id: int
    event_type: str
    timestamp_ms: int
    end_timestamp_ms: int | None
    description: str | None
    payload: dict
    confidence: float | None
    created_at: datetime
    updated_at: datetime


class AuditLogRead(ORMModel):
    id: int
    occurred_at: datetime
    actor: str
    action: str
    entity_type: str
    entity_id: str | None
    details: dict
    previous_hash: str | None
    record_hash: str | None
    note: str | None
