from datetime import UTC, datetime

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api.market_clock_routes import (
    MarketClockAnchorBatch,
    MarketClockAnchorRevocation,
    add_market_clock_anchors,
    get_market_clock_calibration,
    revoke_market_clock_anchor,
)
from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoEvent, VideoSource


def _database():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    return engine


def _video(session: Session) -> Video:
    source = VideoSource(
        source_type="upload",
        source_uri="local-video://clock-calibration.mp4",
        title="Clock calibration",
        metadata_json={},
    )
    session.add(source)
    session.flush()
    video = Video(
        source_id=source.id,
        title="Clock calibration",
        status="stored",
        metadata_json={},
    )
    session.add(video)
    session.commit()
    return video


def _payload() -> MarketClockAnchorBatch:
    origin = datetime(2026, 12, 12, 10, 0, tzinfo=UTC)
    anchors = []
    for index, video_ms in enumerate((0, 10_000, 20_000)):
        market_ms = round(origin.timestamp() * 1000 + video_ms * 1.0001)
        anchors.append(
            {
                "video_timestamp_ms": video_ms,
                "market_time_utc": datetime.fromtimestamp(market_ms / 1000, UTC).isoformat(),
                "source_id": f"clock-frame-{index}",
            }
        )
    return MarketClockAnchorBatch(anchors=anchors)


def test_market_clock_anchor_api_persists_reviewer_provenance(monkeypatch):
    monkeypatch.setattr(
        "trading_intelligence.api.market_clock_routes.require_zone_reviewer",
        lambda token: "reviewer-verified" if token == "secret" else None,
    )
    engine = _database()
    try:
        with Session(engine, expire_on_commit=False) as session:
            video = _video(session)
            result = add_market_clock_anchors(video.id, _payload(), session, "secret")

            assert result["status"] == "calibrated"
            assert result["anchor_count"] == 3
            assert {item["reviewer"] for item in result["anchors"]} == {"reviewer-verified"}
            mapped = get_market_clock_calibration(
                video.id, session, video_timestamp_ms=10_000
            )
            assert mapped["frame_mapping"]["status"] == "mapped"
            assert mapped["frame_mapping"]["market_time_verified"] is True
            events = list(session.scalars(select(VideoEvent)).all())
            assert len(events) == 3
            assert all(item.payload["verified"] is True for item in events)
    finally:
        engine.dispose()


def test_market_clock_anchor_api_rejects_duplicate_sources_or_timestamps(monkeypatch):
    monkeypatch.setattr(
        "trading_intelligence.api.market_clock_routes.require_zone_reviewer",
        lambda token: "reviewer",
    )
    engine = _database()
    try:
        with Session(engine) as session:
            video = _video(session)
            payload = _payload()
            payload.anchors[1].video_timestamp_ms = payload.anchors[0].video_timestamp_ms
            with pytest.raises(HTTPException) as exc_info:
                add_market_clock_anchors(video.id, payload, session, "secret")
            assert exc_info.value.status_code == 422
            assert session.scalars(select(VideoEvent)).all() == []
    finally:
        engine.dispose()


def test_market_clock_anchor_api_rejects_replayed_anchor_batch(monkeypatch):
    monkeypatch.setattr(
        "trading_intelligence.api.market_clock_routes.require_zone_reviewer",
        lambda token: "reviewer",
    )
    engine = _database()
    try:
        with Session(engine) as session:
            video = _video(session)
            payload = _payload()
            add_market_clock_anchors(video.id, payload, session, "secret")
            with pytest.raises(HTTPException) as exc_info:
                add_market_clock_anchors(video.id, payload, session, "secret")
            assert exc_info.value.status_code == 409
            assert len(session.scalars(select(VideoEvent)).all()) == 3
    finally:
        engine.dispose()


def test_market_clock_calibration_get_returns_unresolved_without_anchors():
    engine = _database()
    try:
        with Session(engine) as session:
            video = _video(session)
            result = get_market_clock_calibration(video.id, session)
            assert result["status"] == "unresolved"
            assert result["calibration"]["reason"] == "insufficient_verified_anchors"
    finally:
        engine.dispose()


def test_market_clock_calibration_api_returns_404_for_unknown_video():
    engine = _database()
    try:
        with Session(engine) as session:
            with pytest.raises(HTTPException) as exc_info:
                get_market_clock_calibration(404, session)
            assert exc_info.value.status_code == 404
    finally:
        engine.dispose()


def test_revoke_clock_anchor_is_append_only_and_removes_it_from_calibration(monkeypatch):
    monkeypatch.setattr(
        "trading_intelligence.api.market_clock_routes.require_zone_reviewer",
        lambda token: "reviewer",
    )
    engine = _database()
    try:
        with Session(engine) as session:
            video = _video(session)
            add_market_clock_anchors(video.id, _payload(), session, "secret")
            result = revoke_market_clock_anchor(
                video.id,
                "clock-frame-1",
                MarketClockAnchorRevocation(reason="Chart clock OCR was misread."),
                session,
                "secret",
            )

            assert result["anchor_count"] == 2
            assert result["status"] == "unresolved"
            assert result["revocations"] == [
                {
                    "source_id": "clock-frame-1",
                    "reason": "Chart clock OCR was misread.",
                    "reviewer": "reviewer",
                }
            ]
            events = list(session.scalars(select(VideoEvent)).all())
            assert len(events) == 4
            assert sum(item.event_type == "market_clock_anchor_verified" for item in events) == 3
            assert sum(item.event_type == "market_clock_anchor_revoked" for item in events) == 1
    finally:
        engine.dispose()


def test_clock_anchor_cannot_be_revoked_twice(monkeypatch):
    monkeypatch.setattr(
        "trading_intelligence.api.market_clock_routes.require_zone_reviewer",
        lambda token: "reviewer",
    )
    engine = _database()
    try:
        with Session(engine) as session:
            video = _video(session)
            add_market_clock_anchors(video.id, _payload(), session, "secret")
            payload = MarketClockAnchorRevocation(reason="Reviewer invalidated this frame.")
            revoke_market_clock_anchor(video.id, "clock-frame-0", payload, session, "secret")
            with pytest.raises(HTTPException) as exc_info:
                revoke_market_clock_anchor(
                    video.id, "clock-frame-0", payload, session, "secret"
                )
            assert exc_info.value.status_code == 409
            assert len(session.scalars(select(VideoEvent)).all()) == 4
    finally:
        engine.dispose()
