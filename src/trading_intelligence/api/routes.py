from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from trading_intelligence.api.schemas import (
    AuditLogRead,
    EvidenceCreate,
    EvidenceRead,
    StrategyCreate,
    StrategyRead,
    StrategyVersionCreate,
    StrategyVersionRead,
    TraderCreate,
    TraderRead,
    TraderUpdate,
    VideoCreate,
    VideoEventCreate,
    VideoEventRead,
    VideoRead,
    VideoSourceCreate,
    VideoSourceRead,
)
from trading_intelligence.database.models import (
    AuditLog,
    Evidence,
    Strategy,
    StrategyVersion,
    Trader,
    Video,
    VideoEvent,
    VideoSource,
)
from trading_intelligence.database.session import get_db
from trading_intelligence.governance.audit import append_audit, verify_audit_chain

router = APIRouter(prefix="/api/v1", tags=["platform-data"])


def _flush(session: Session) -> None:
    try:
        session.flush()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The record conflicts with an existing record or references a missing record.",
        ) from exc


def _commit(session: Session) -> None:
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The record conflicts with an existing record or references a missing record.",
        ) from exc


@router.get("/traders", response_model=list[TraderRead])
def list_traders(session: Session = Depends(get_db)) -> list[Trader]:
    return list(session.scalars(select(Trader).order_by(Trader.id.desc())).all())


@router.post("/traders", response_model=TraderRead, status_code=status.HTTP_201_CREATED)
def create_trader(payload: TraderCreate, session: Session = Depends(get_db)) -> Trader:
    trader = Trader(**payload.model_dump())
    session.add(trader)
    _flush(session)
    append_audit(
        session, actor="local-user", action="trader.created",
        entity_type="trader", entity_id=trader.id,
        details={"display_name": trader.display_name},
    )
    _commit(session)
    session.refresh(trader)
    return trader


@router.get("/traders/{trader_id}", response_model=TraderRead)
def get_trader(trader_id: int, session: Session = Depends(get_db)) -> Trader:
    trader = session.get(Trader, trader_id)
    if trader is None:
        raise HTTPException(status_code=404, detail="Trader not found.")
    return trader


@router.patch("/traders/{trader_id}", response_model=TraderRead)
def update_trader(
    trader_id: int, payload: TraderUpdate, session: Session = Depends(get_db)
) -> Trader:
    trader = session.get(Trader, trader_id)
    if trader is None:
        raise HTTPException(status_code=404, detail="Trader not found.")
    changes = payload.model_dump(exclude_unset=True)
    for key, value in changes.items():
        setattr(trader, key, value)
    append_audit(
        session, actor="local-user", action="trader.updated",
        entity_type="trader", entity_id=trader.id,
        details={"changed_fields": sorted(changes)},
    )
    _commit(session)
    session.refresh(trader)
    return trader


@router.get("/video-sources", response_model=list[VideoSourceRead])
def list_video_sources(session: Session = Depends(get_db)) -> list[VideoSource]:
    return list(session.scalars(select(VideoSource).order_by(VideoSource.id.desc())).all())


@router.post(
    "/video-sources", response_model=VideoSourceRead, status_code=status.HTTP_201_CREATED
)
def create_video_source(
    payload: VideoSourceCreate, session: Session = Depends(get_db)
) -> VideoSource:
    source = VideoSource(
        source_type=payload.source_type,
        source_uri=payload.source_uri,
        title=payload.title,
        metadata_json=payload.metadata,
    )
    session.add(source)
    _flush(session)
    append_audit(
        session, actor="local-user", action="video_source.registered",
        entity_type="video_source", entity_id=source.id,
        details={"source_type": source.source_type},
    )
    _commit(session)
    session.refresh(source)
    return source


@router.get("/videos", response_model=list[VideoRead])
def list_videos(session: Session = Depends(get_db)) -> list[Video]:
    return list(session.scalars(select(Video).order_by(Video.id.desc())).all())


@router.post("/videos", response_model=VideoRead, status_code=status.HTTP_201_CREATED)
def create_video(payload: VideoCreate, session: Session = Depends(get_db)) -> Video:
    video = Video(
        **payload.model_dump(exclude={"metadata"}),
        metadata_json=payload.metadata,
    )
    session.add(video)
    _flush(session)
    append_audit(
        session, actor="local-user", action="video.registered",
        entity_type="video", entity_id=video.id,
        details={"title": video.title, "source_id": video.source_id},
    )
    _commit(session)
    session.refresh(video)
    return video


@router.get("/evidence", response_model=list[EvidenceRead])
def list_evidence(session: Session = Depends(get_db)) -> list[Evidence]:
    return list(session.scalars(select(Evidence).order_by(Evidence.id.desc())).all())


@router.post("/evidence", response_model=EvidenceRead, status_code=status.HTTP_201_CREATED)
def create_evidence(
    payload: EvidenceCreate, session: Session = Depends(get_db)
) -> Evidence:
    evidence = Evidence(**payload.model_dump())
    session.add(evidence)
    _flush(session)
    append_audit(
        session, actor="local-user", action="evidence.created",
        entity_type="evidence", entity_id=evidence.id,
        details={
            "video_id": evidence.video_id,
            "evidence_type": evidence.evidence_type,
            "verification_status": evidence.verification_status,
        },
    )
    _commit(session)
    session.refresh(evidence)
    return evidence


@router.get("/strategies", response_model=list[StrategyRead])
def list_strategies(session: Session = Depends(get_db)) -> list[Strategy]:
    return list(session.scalars(select(Strategy).order_by(Strategy.id.desc())).all())


@router.post("/strategies", response_model=StrategyRead, status_code=status.HTTP_201_CREATED)
def create_strategy(
    payload: StrategyCreate, session: Session = Depends(get_db)
) -> Strategy:
    strategy = Strategy(**payload.model_dump())
    session.add(strategy)
    _flush(session)
    append_audit(
        session, actor="local-user", action="strategy.created",
        entity_type="strategy", entity_id=strategy.id,
        details={"name": strategy.name, "market": strategy.market},
    )
    _commit(session)
    session.refresh(strategy)
    return strategy


@router.get(
    "/strategies/{strategy_id}/versions", response_model=list[StrategyVersionRead]
)
def list_strategy_versions(
    strategy_id: int, session: Session = Depends(get_db)
) -> list[StrategyVersion]:
    if session.get(Strategy, strategy_id) is None:
        raise HTTPException(status_code=404, detail="Strategy not found.")
    statement = (
        select(StrategyVersion)
        .where(StrategyVersion.strategy_id == strategy_id)
        .order_by(StrategyVersion.version_number)
    )
    return list(session.scalars(statement).all())


@router.post(
    "/strategies/{strategy_id}/versions",
    response_model=StrategyVersionRead,
    status_code=status.HTTP_201_CREATED,
)
def create_strategy_version(
    strategy_id: int,
    payload: StrategyVersionCreate,
    session: Session = Depends(get_db),
) -> StrategyVersion:
    if session.get(Strategy, strategy_id) is None:
        raise HTTPException(status_code=404, detail="Strategy not found.")
    version = StrategyVersion(strategy_id=strategy_id, **payload.model_dump())
    session.add(version)
    _flush(session)
    append_audit(
        session, actor="local-user", action="strategy_version.created",
        entity_type="strategy_version", entity_id=version.id,
        details={
            "strategy_id": strategy_id,
            "version_number": version.version_number,
            "version_kind": version.version_kind,
        },
    )
    _commit(session)
    session.refresh(version)
    return version


@router.get("/video-events", response_model=list[VideoEventRead])
def list_video_events(session: Session = Depends(get_db)) -> list[VideoEvent]:
    return list(session.scalars(select(VideoEvent).order_by(VideoEvent.id.desc())).all())


@router.post(
    "/video-events", response_model=VideoEventRead, status_code=status.HTTP_201_CREATED
)
def create_video_event(
    payload: VideoEventCreate, session: Session = Depends(get_db)
) -> VideoEvent:
    event = VideoEvent(**payload.model_dump())
    session.add(event)
    _flush(session)
    append_audit(
        session, actor="local-user", action="video_event.detected",
        entity_type="video_event", entity_id=event.id,
        details={"video_id": event.video_id, "event_type": event.event_type},
    )
    _commit(session)
    session.refresh(event)
    return event


@router.get("/audit-logs", response_model=list[AuditLogRead])
def list_audit_logs(session: Session = Depends(get_db)) -> list[AuditLog]:
    return list(
        session.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(500)).all()
    )



@router.get("/audit-logs/verify", tags=["audit"])
def verify_audit_logs(session: Session = Depends(get_db)) -> dict:
    return verify_audit_chain(session)
