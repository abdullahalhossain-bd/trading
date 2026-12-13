import hashlib
import hmac
import json
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Header,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, HTMLResponse
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from trading_intelligence.api.schemas import (
    AuditLogRead,
    EvidenceCreate,
    EvidenceRead,
    StrategyCreate,
    StrategyRead,
    StrategyVersionCreate,
    StrategyVersionRead,
    StrategyVersionReview,
    TraderCreate,
    TraderRead,
    TraderUpdate,
    VideoCreate,
    VideoEventCreate,
    VideoEventRead,
    VideoRead,
    VideoSourceCreate,
    VideoSourceRead,
    VideoURLIngestRequest,
    ZoneEvidenceReviewRequest,
)
from trading_intelligence.core.settings import get_settings
from trading_intelligence.database.models import (
    AuditLog,
    Evidence,
    Strategy,
    StrategyVersion,
    Trader,
    Video,
    VideoEvent,
    VideoProcessingJob,
    VideoSource,
)
from trading_intelligence.database.session import get_db
from trading_intelligence.governance.audit import append_audit, verify_audit_chain
from trading_intelligence.video.chart_matching import ChartMappingError
from trading_intelligence.video.chart_pipeline import analyze_chart_image
from trading_intelligence.video.chart_vision import (
    ChartFrameReadError,
    ChartOCRUnavailableError,
    analyze_chart_frame,
)
from trading_intelligence.video.events import (
    EventDetectionUnavailableError,
    EventFrameReadError,
    detect_visual_events,
)
from trading_intelligence.video.ffmpeg import (
    FFmpegUnavailableError,
    MediaProcessingError,
    extract_frames,
    probe_frame_pts,
    probe_video,
)
from trading_intelligence.video.frame_timeline import (
    build_estimated_frame_timeline,
    build_frame_timeline,
    load_frame_timestamp,
    load_frame_timestamps,
    write_frame_timeline,
)
from trading_intelligence.video.job_queue import enqueue_video_processing
from trading_intelligence.video.media_validation import validate_video_file
from trading_intelligence.video.opencv import (
    FrameReadError,
    OpenCVUnavailableError,
    inspect_frame,
)
from trading_intelligence.video.stage_checkpoints import write_json_atomic
from trading_intelligence.video.storage import (
    ALLOWED_VIDEO_SUFFIXES,
    InsufficientStorageError,
    UnsupportedVideoTypeError,
    VideoStorage,
    VideoStorageError,
    VideoTooLargeError,
)
from trading_intelligence.video.transcript_analysis import analyze_transcript

router = APIRouter(prefix="/api/v1", tags=["platform-data"])


def require_zone_reviewer(
    reviewer_token: str | None = Header(default=None, alias="X-Reviewer-Token"),
) -> str:
    """Resolve a reviewer identity from a configured secret token; never trust request text."""
    credentials = get_settings().zone_review_api_keys
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Zone review authentication is not configured.",
        )
    if not isinstance(reviewer_token, str) or not reviewer_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid reviewer token is required.",
        )
    matched_identity = None
    for configured_token, identity in credentials.items():
        if (
            isinstance(configured_token, str)
            and configured_token
            and isinstance(identity, str)
            and identity.strip()
            and reviewer_token.isascii()
            and configured_token.isascii()
            and hmac.compare_digest(reviewer_token, configured_token)
        ):
            matched_identity = identity.strip()
    if matched_identity is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid reviewer credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return matched_identity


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
        session,
        actor="local-user",
        action="trader.created",
        entity_type="trader",
        entity_id=trader.id,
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
        session,
        actor="local-user",
        action="trader.updated",
        entity_type="trader",
        entity_id=trader.id,
        details={"changed_fields": sorted(changes)},
    )
    _commit(session)
    session.refresh(trader)
    return trader


@router.get("/video-sources", response_model=list[VideoSourceRead])
def list_video_sources(session: Session = Depends(get_db)) -> list[VideoSource]:
    return list(session.scalars(select(VideoSource).order_by(VideoSource.id.desc())).all())


@router.post("/video-sources", response_model=VideoSourceRead, status_code=status.HTTP_201_CREATED)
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
        session,
        actor="local-user",
        action="video_source.registered",
        entity_type="video_source",
        entity_id=source.id,
        details={"source_type": source.source_type},
    )
    _commit(session)
    session.refresh(source)
    return source


@router.get("/videos", response_model=list[VideoRead])
def list_videos(session: Session = Depends(get_db)) -> list[Video]:
    return list(session.scalars(select(Video).order_by(Video.id.desc())).all())


@router.get("/videos/{video_id}/zone-evidence")
def get_video_zone_evidence(video_id: int, session: Session = Depends(get_db)) -> dict:
    """Return the auditable JSON evidence bundle created by automatic video processing."""

    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")

    evidence_meta = (video.metadata_json or {}).get("zone_evidence") or {}
    relative_path = evidence_meta.get("path")
    if not isinstance(relative_path, str) or not relative_path:
        raise HTTPException(
            status_code=409,
            detail=(
                "Zone evidence is not available; automatic video processing may still be running."
            ),
        )

    storage = VideoStorage()
    evidence_path = (storage.root / relative_path).resolve()
    if evidence_path == storage.root or storage.root not in evidence_path.parents:
        raise HTTPException(status_code=422, detail="Invalid zone evidence path metadata.")
    if not evidence_path.is_file():
        raise HTTPException(status_code=404, detail="Zone evidence file was not found.")

    try:
        document = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Zone evidence file is unreadable.") from exc
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != "video_zone_evidence_v1"
        or document.get("video_id") != video_id
        or not isinstance(document.get("records"), list)
    ):
        raise HTTPException(status_code=422, detail="Zone evidence document has an invalid schema.")

    review_events = list(
        session.scalars(
            select(VideoEvent)
            .where(
                VideoEvent.video_id == video_id,
                VideoEvent.event_type == "zone_human_review",
            )
            .order_by(VideoEvent.timestamp_ms, VideoEvent.id)
        ).all()
    )
    reviews_by_zone: dict[str, list[dict]] = {}
    for event in review_events:
        payload = event.payload or {}
        zone_id = payload.get("zone_id")
        if isinstance(zone_id, str):
            reanalysis_status = payload.get("reanalysis_status")
            reanalysis_job_id = payload.get("reanalysis_job_id")
            if type(reanalysis_job_id) is int:
                reanalysis_job = session.get(VideoProcessingJob, reanalysis_job_id)
                if reanalysis_job is not None and reanalysis_job.video_id == video_id:
                    reanalysis_status = {
                        "queued": "queued",
                        "retrying": "queued",
                        "running": "running",
                        "completed": "completed",
                        "failed": "failed",
                    }.get(reanalysis_job.status, reanalysis_job.status)
            reviews_by_zone.setdefault(zone_id, []).append(
                {
                    "review_event_id": event.id,
                    "review_version": payload.get("review_version"),
                    "source_evidence_sha256": payload.get("source_evidence_sha256"),
                    "decision": payload.get("decision"),
                    "reviewer": payload.get("reviewer"),
                    "rationale": payload.get("rationale"),
                    "correction": payload.get("correction") or {},
                    "reanalysis_status": reanalysis_status,
                    "reanalysis_job_id": reanalysis_job_id,
                    "created_at": event.created_at.isoformat(),
                }
            )
    for record in document["records"]:
        history = reviews_by_zone.get(record.get("zone_id"), [])
        record["review_history"] = history
        record["latest_review"] = history[-1] if history else None
        if history:
            latest_review = history[-1]
            decision = latest_review["decision"]
            if decision == "corrected":
                record["review_status"] = {
                    "queued": "correction_reanalysis_queued",
                    "running": "correction_reanalysis_running",
                    "completed": "correction_reprocessed_needs_approval",
                    "failed": "correction_reanalysis_failed",
                }.get(latest_review.get("reanalysis_status"), "correction_reanalysis_queued")
            else:
                record["review_status"] = {
                    "approved": "human_approved",
                    "rejected": "human_rejected",
                }.get(decision, "pending_review")
    return document


@router.get("/videos/{video_id}/zone-evidence/versions/{evidence_sha256}")
def get_video_zone_evidence_version(
    video_id: int,
    evidence_sha256: str,
    session: Session = Depends(get_db),
) -> dict:
    """Return an immutable archived zone-evidence snapshot by its SHA-256 identity."""
    if len(evidence_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in evidence_sha256
    ):
        raise HTTPException(status_code=404, detail="Evidence version not found.")
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    storage = VideoStorage()
    archive_path = (
        storage.root
        / "processed"
        / f"video_{video_id}"
        / "versions"
        / f"zone_evidence_{evidence_sha256}.json"
    )
    resolved_path = archive_path.resolve()
    if storage.root not in resolved_path.parents or not resolved_path.is_file():
        raise HTTPException(status_code=404, detail="Evidence version not found.")
    if storage.sha256_file(resolved_path) != evidence_sha256:
        raise HTTPException(status_code=409, detail="Archived evidence integrity check failed.")
    try:
        document = json.loads(resolved_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Archived evidence is unreadable.") from exc
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != "video_zone_evidence_v1"
        or document.get("video_id") != video_id
    ):
        raise HTTPException(status_code=422, detail="Archived evidence has an invalid schema.")
    return document


@router.post(
    "/videos/{video_id}/zone-evidence/{zone_id}/review",
    status_code=status.HTTP_201_CREATED,
)
def review_video_zone_evidence(
    video_id: int,
    zone_id: str,
    payload: ZoneEvidenceReviewRequest,
    reviewer_identity: str = Depends(require_zone_reviewer),
    session: Session = Depends(get_db),
) -> dict:
    """Append a human decision/correction without modifying original AI evidence."""

    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    evidence_meta = (video.metadata_json or {}).get("zone_evidence") or {}
    relative_path = evidence_meta.get("path")
    if not isinstance(relative_path, str) or not relative_path:
        raise HTTPException(status_code=409, detail="Zone evidence is not available.")

    storage = VideoStorage()
    evidence_path = (storage.root / relative_path).resolve()
    if evidence_path == storage.root or storage.root not in evidence_path.parents:
        raise HTTPException(status_code=422, detail="Invalid zone evidence path metadata.")
    if not evidence_path.is_file():
        raise HTTPException(status_code=404, detail="Zone evidence file was not found.")
    try:
        document = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Zone evidence file is unreadable.") from exc
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != "video_zone_evidence_v1"
        or document.get("video_id") != video_id
        or not isinstance(document.get("records"), list)
    ):
        raise HTTPException(status_code=422, detail="Zone evidence document has an invalid schema.")

    record = next(
        (item for item in document["records"] if item.get("zone_id") == zone_id),
        None,
    )
    if record is None:
        raise HTTPException(status_code=404, detail="Zone evidence record not found.")
    frame_reference = record.get("frame_reference") or {}
    if payload.decision == "approved":
        relative_frame_path = frame_reference.get("path")
        if (
            frame_reference.get("status") != "available"
            or not isinstance(relative_frame_path, str)
            or not isinstance(frame_reference.get("sha256"), str)
        ):
            raise HTTPException(
                status_code=409,
                detail="Zone evidence cannot be approved without its original frame.",
            )
        frame_path = (storage.root / relative_frame_path).resolve()
        if (
            storage.root not in frame_path.parents
            or not frame_path.is_file()
            or storage.sha256_file(frame_path) != frame_reference["sha256"]
        ):
            raise HTTPException(
                status_code=409,
                detail="Original frame is missing or its SHA-256 integrity check failed.",
            )
    if payload.decision == "corrected" and not payload.correction:
        raise HTTPException(
            status_code=422,
            detail="A non-empty correction object is required for corrected decisions.",
        )

    previous_reviews = list(
        session.scalars(
            select(VideoEvent).where(
                VideoEvent.video_id == video_id,
                VideoEvent.event_type == "zone_human_review",
            )
        ).all()
    )
    review_version = 1 + sum(
        1 for item in previous_reviews if (item.payload or {}).get("zone_id") == zone_id
    )
    evidence_sha256 = storage.sha256_file(evidence_path)
    event_payload = {
        "schema_version": "zone_review_event_v1",
        "review_version": review_version,
        "source_evidence_sha256": evidence_sha256,
        "zone_id": zone_id,
        "decision": payload.decision,
        "reviewer": reviewer_identity,
        "rationale": payload.rationale,
        "correction": payload.correction,
        "source_event_id": record.get("source_event_id"),
        "source_frame_sha256": (record.get("frame_reference") or {}).get("sha256"),
        "source_video_sha256": record.get("video_sha256"),
        "reanalysis_status": ("pending" if payload.decision == "corrected" else "not_required"),
    }
    event = VideoEvent(
        video_id=video_id,
        event_type="zone_human_review",
        timestamp_ms=record.get("timestamp_ms") or 0,
        description=f"Zone {zone_id} {payload.decision} by {reviewer_identity}"[:1000],
        payload=event_payload,
        idempotency_key=f"zone-review:{video_id}:{zone_id}:v{review_version}",
    )
    session.add(event)
    _flush(session)
    reanalysis_job = None
    if payload.decision == "corrected":
        correction_fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "video_id": video_id,
                    "zone_id": zone_id,
                    "review_version": review_version,
                    "source_evidence_sha256": evidence_sha256,
                    "correction": payload.correction,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        reanalysis_version = f"zone-review-v{review_version}-{correction_fingerprint[:16]}"
        reanalysis_job, _created = enqueue_video_processing(
            session,
            video_id,
            pipeline_version=reanalysis_version,
        )
        reanalysis_job.result_json = {
            "job_kind": "zone_correction_reanalysis",
            "source_evidence_sha256": evidence_sha256,
            "correction_fingerprint": correction_fingerprint,
            "zone_id": zone_id,
            "review_version": review_version,
        }
        event_payload["reanalysis_status"] = "queued"
        event_payload["reanalysis_job_id"] = reanalysis_job.id
        event_payload["reanalysis_fingerprint"] = correction_fingerprint
        event.payload = dict(event_payload)
        flag_modified(event, "payload")
        session.flush()
    append_audit(
        session,
        actor=reviewer_identity,
        action=f"zone_evidence.{payload.decision}",
        entity_type="video_event",
        entity_id=event.id,
        details={
            "video_id": video_id,
            "zone_id": zone_id,
            "review_version": review_version,
            "source_evidence_sha256": evidence_sha256,
            "source_event_id": record.get("source_event_id"),
            "rationale": payload.rationale,
        },
    )
    _commit(session)
    session.refresh(event)
    return {
        "video_id": video_id,
        "zone_id": zone_id,
        "review_event_id": event.id,
        "review_version": review_version,
        "decision": payload.decision,
        "review_status": {
            "approved": "human_approved",
            "rejected": "human_rejected",
            "corrected": "correction_reanalysis_queued",
        }[payload.decision],
        "reanalysis_status": event_payload["reanalysis_status"],
        "reanalysis_job_id": reanalysis_job.id if reanalysis_job is not None else None,
        "reanalysis_fingerprint": event_payload.get("reanalysis_fingerprint"),
        "original_evidence_preserved": True,
    }


@router.get("/videos/{video_id}/zone-evidence/frames/{frame_name}")
def get_video_zone_evidence_frame(
    video_id: int,
    frame_name: str,
    session: Session = Depends(get_db),
) -> FileResponse:
    """Serve only an extracted JPEG frame inside the configured video storage root."""
    if (
        not frame_name.startswith("frame_")
        or not frame_name.endswith(".jpg")
        or len(frame_name) != 16
        or not frame_name[6:12].isdigit()
    ):
        raise HTTPException(status_code=404, detail="Evidence frame not found.")

    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    extraction = (video.metadata_json or {}).get("frame_extraction") or {}
    relative_dir = extraction.get("output_dir")
    if not isinstance(relative_dir, str) or not relative_dir:
        raise HTTPException(status_code=404, detail="Extracted video frames were not found.")

    storage = VideoStorage()
    frame_dir = (storage.root / relative_dir).resolve()
    if frame_dir == storage.root or storage.root not in frame_dir.parents:
        raise HTTPException(status_code=422, detail="Invalid frame directory metadata.")
    frame_path = (frame_dir / frame_name).resolve()
    if frame_path.parent != frame_dir or not frame_path.is_file():
        raise HTTPException(status_code=404, detail="Evidence frame not found.")
    return FileResponse(frame_path, media_type="image/jpeg", content_disposition_type="inline")


@router.get("/dashboard", response_class=HTMLResponse)
def get_unified_dashboard() -> HTMLResponse:
    """Serve a small local dashboard for video ingestion and pipeline review."""
    html = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Trading Intelligence Pipeline</title><style>
:root{color-scheme:dark;font-family:Inter,system-ui,sans-serif;background:#0d1117;color:#e6edf3}
body{margin:0 auto;max-width:1050px;padding:24px}h1{margin:0 0 8px}
.sub{color:#9da7b3;margin-bottom:20px}.panel{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:16px;margin:12px 0}
form{display:flex;gap:8px}input{flex:1;padding:10px;border:1px solid #30363d;border-radius:7px;background:#0d1117;color:#e6edf3}
button{padding:10px 14px;border:0;border-radius:7px;background:#238636;color:white;font-weight:700}
pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:0}.progress{height:10px;background:#30363d;border-radius:10px;overflow:hidden}
.fill{height:100%;background:#3fb950;width:0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}
.card{background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:12px}.error{color:#ff7b72}
</style></head><body>
<h1>Trading Intelligence Pipeline</h1><div class="sub">Local-first video ingestion, evidence review and research status</div>
<div class="panel"><form id="import-form"><input id="url" type="url" required placeholder="YouTube or supported video URL">
<button type="submit">Import & process</button></form><div id="import-status" style="margin-top:10px"></div></div>
<div class="grid"><div class="card"><b>Processing</b><div class="progress"><div id="fill" class="fill"></div></div><pre id="processing">No video selected</pre></div>
<div class="card"><b>Evidence status</b><pre id="evidence">—</pre></div>
<div class="card"><b>Research status</b><pre id="research">—</pre></div></div>
<script>
let videoId=null,timer=null;
function show(obj){return JSON.stringify(obj,null,2)}
async function importVideo(event){
 event.preventDefault(); const url=document.getElementById("url").value;
 document.getElementById("import-status").textContent="Queueing…";
 try{
  const response=await fetch("/api/v1/videos/import",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({url})});
  const data=await response.json(); if(!response.ok)throw new Error(data.detail||"Import failed");
  document.getElementById("import-status").textContent=data.status||"Queued";
  videoId=data.video_id||null;
  if(!videoId&&data.status_url){} 
  if(!videoId&&data.download_job_id){
   const poll=async()=>{const r=await fetch("/api/v1/videos/youtube-imports/"+data.download_job_id);const j=await r.json();
    if(j.video_id){videoId=j.video_id;await refresh();clearInterval(downloadTimer)}};
   var downloadTimer=setInterval(poll,2000);poll();
  } else if(videoId){refresh();timer=setInterval(refresh,2000)}
 }catch(error){document.getElementById("import-status").innerHTML='<span class="error">'+String(error.message)+'</span>'}
}
async function refresh(){
 if(!videoId)return;
 try{
  const r=await fetch("/api/v1/videos/"+videoId+"/processing");const d=await r.json();
  const p=d.processing||{};document.getElementById("fill").style.width=(p.progress_percent||0)+"%";
  document.getElementById("processing").textContent=show({video_status:d.video_status,status:p.status,stage:p.stage,progress_percent:p.progress_percent,completed_stages:p.completed_stages,error:p.error});
  document.getElementById("evidence").textContent=show({observation_ledger:d.observation_ledger,zone_evidence:d.zone_evidence,transcript:d.qwen_transcript_intelligence});
  document.getElementById("research").textContent=show({strategy_research:d.strategy_research,learning_orchestration:d.learning_orchestration,backtest_validation:d.backtest_validation,auto_self_learning:d.auto_self_learning,live_execution_enabled:false});
 }catch(error){document.getElementById("processing").textContent=String(error)}
}
document.getElementById("import-form").addEventListener("submit",importVideo);
</script></body></html>"""
    return HTMLResponse(content=html)


@router.get("/videos/{video_id}/zone-dashboard", response_class=HTMLResponse)
def get_video_zone_dashboard(video_id: int) -> HTMLResponse:
    """Serve a lightweight live dashboard for chart-zone analysis progress."""
    html = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chart Zone Intelligence</title><style>
:root{color-scheme:dark;font-family:Inter,system-ui,sans-serif;background:#10151d;color:#e8edf5}
body{margin:0;padding:24px;max-width:1100px;margin:auto}h1{font-size:26px;margin:0 0 6px}
.sub{color:#9ba9bb;margin-bottom:22px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.card{background:#1a2330;border:1px solid #2b394b;border-radius:12px;padding:16px}
.k{color:#9ba9bb;font-size:12px;text-transform:uppercase;letter-spacing:.06em}.v{font-size:28px;font-weight:700;margin-top:8px}
.bar{height:9px;background:#2b394b;border-radius:9px;overflow:hidden;margin-top:9px}.fill{height:100%;width:0;background:#52b788}
.status{padding:12px 14px;background:#1a2330;border-radius:10px;margin:16px 0;color:#c7d2e0}
small{color:#9ba9bb}.error{color:#ff9b9b}
</style></head><body><h1>Chart Zone Intelligence</h1>
<div class="sub">Video #__VIDEO_ID__ · Live processing metrics (refreshes every 2 seconds)</div>
<div id="status" class="status">Loading progress…</div>
<div class="grid" id="metrics"></div><script>
const videoId=__VIDEO_ID__;
const fields = [
 ["Frames inspected locally", "frames_inspected_locally"],
 ["Frames with line candidates", "frames_with_line_candidates"],
 ["Line candidates detected", "line_candidate_count"],
 ["Lines sent to AI", "lines_sent_to_ai"],
 ["Lines not sent to AI", "lines_not_sent_to_ai"],
 ["Zones detected / reused", "zones_detected"],
 ["AI frames requested", "ai_frames_sent"],
 ["AI frames completed", "ai_frames_completed"],
 ["AI frames failed", "ai_frames_failed"],
 ["AI frames deferred for retry", "ai_frames_deferred"],
 ["AI frames not sent", "ai_frames_not_sent"],
 ["Reused from Zone Memory", "ai_frames_reused_from_memory"]
];
async function refresh() {
 try {
  const response = await fetch("/api/v1/videos/" + videoId + "/progress");
  if (!response.ok) throw new Error("HTTP " + response.status);
  const data = await response.json();
  const pipeline = data.pipeline || {};
  const zones = pipeline.zone_analysis || {};
  const memory = zones.zone_memory_enabled
   ? "enabled (" + zones.zone_memory_symbol + " / " + zones.zone_memory_timeframe + ")"
   : "waiting for explicit symbol + timeframe";
  const status = [
   "Pipeline: " + (pipeline.status || "unknown"),
   "Stage: " + (pipeline.stage || "—"),
   "Progress: " + (pipeline.progress_percent ?? 0) + "%",
   "Memory: " + memory
  ];
  document.getElementById("status").textContent = status.join(" · ");
  document.getElementById("metrics").innerHTML = fields.map(function (field) {
   const label = field[0];
   const key = field[1];
   const value = Number(zones[key] || 0).toLocaleString();
   return '<div class="card"><div class="k">' + label +
    '</div><div class="v">' + value + '</div></div>';
  }).join("");
 } catch (error) {
  document.getElementById("status").textContent =
   "Unable to load progress: " + String(error.message);
 }
}
refresh();
setInterval(refresh, 2000);
</script></body></html>""".replace("__VIDEO_ID__", str(video_id))
    return HTMLResponse(content=html)


@router.get("/videos/{video_id}/progress")
def get_video_processing_progress(video_id: int, session: Session = Depends(get_db)) -> dict:
    """Return stage-level and per-chunk progress for a video processing job."""
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    metadata = video.metadata_json or {}
    automatic = metadata.get("automatic_processing") or {}
    transcription = metadata.get("transcription") or {}
    chunk_progress = automatic.get("chunk_progress", {})
    zone_totals = {
        "frames_inspected_locally": 0,
        "frames_with_line_candidates": 0,
        "line_candidate_count": 0,
        "lines_sent_to_ai": 0,
        "lines_not_sent_to_ai": 0,
        "zones_detected": 0,
        "ai_frames_sent": 0,
        "ai_frames_completed": 0,
        "ai_frames_failed": 0,
        "ai_frames_not_sent": 0,
        "ai_frames_reused_from_memory": 0,
    }
    memory_context = {}
    for chunk in chunk_progress.values():
        zone = chunk.get("zone_analysis") or {}
        for key in zone_totals:
            zone_totals[key] += int(zone.get(key, 0))
        if zone.get("zone_memory_enabled"):
            memory_context = zone
    zone_totals["zone_memory_enabled"] = bool(memory_context)
    zone_totals["zone_memory_symbol"] = memory_context.get("zone_memory_symbol")
    zone_totals["zone_memory_timeframe"] = memory_context.get("zone_memory_timeframe")
    zone_totals["model"] = get_settings().openrouter_zone_model
    zone_totals["api_key_configured"] = bool(get_settings().openrouter_api_key)
    return {
        "video_id": video.id,
        "video_status": video.status,
        "pipeline": {
            "status": automatic.get("status", "pending"),
            "stage": automatic.get("stage"),
            "stages": automatic.get("stages", []),
            "completed_stages": automatic.get("completed_stages", []),
            "progress_percent": automatic.get("progress_percent", 0),
            "chunk_progress": automatic.get("chunk_progress", {}),
            "chunk_summary": automatic.get("chunk_summary", {}),
            "zone_analysis": zone_totals,
        },
        "transcription": {
            "status": transcription.get("status", "pending"),
            "chunk_progress": transcription.get("chunk_progress", {}),
        },
    }


@router.post("/videos", response_model=VideoRead, status_code=status.HTTP_201_CREATED)
def create_video(payload: VideoCreate, session: Session = Depends(get_db)) -> Video:
    video = Video(
        **payload.model_dump(exclude={"metadata"}),
        metadata_json=payload.metadata,
    )
    session.add(video)
    _flush(session)
    append_audit(
        session,
        actor="local-user",
        action="video.registered",
        entity_type="video",
        entity_id=video.id,
        details={"title": video.title, "source_id": video.source_id},
    )
    _commit(session)
    session.refresh(video)
    return video


@router.get("/evidence", response_model=list[EvidenceRead])
def list_evidence(session: Session = Depends(get_db)) -> list[Evidence]:
    return list(session.scalars(select(Evidence).order_by(Evidence.id.desc())).all())


@router.post("/evidence", response_model=EvidenceRead, status_code=status.HTTP_201_CREATED)
def create_evidence(payload: EvidenceCreate, session: Session = Depends(get_db)) -> Evidence:
    evidence = Evidence(**payload.model_dump())
    session.add(evidence)
    _flush(session)
    append_audit(
        session,
        actor="local-user",
        action="evidence.created",
        entity_type="evidence",
        entity_id=evidence.id,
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
def create_strategy(payload: StrategyCreate, session: Session = Depends(get_db)) -> Strategy:
    strategy = Strategy(**payload.model_dump())
    session.add(strategy)
    _flush(session)
    append_audit(
        session,
        actor="local-user",
        action="strategy.created",
        entity_type="strategy",
        entity_id=strategy.id,
        details={"name": strategy.name, "market": strategy.market},
    )
    _commit(session)
    session.refresh(strategy)
    return strategy


@router.get("/strategies/{strategy_id}/versions", response_model=list[StrategyVersionRead])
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
        session,
        actor="local-user",
        action="strategy_version.created",
        entity_type="strategy_version",
        entity_id=version.id,
        details={
            "strategy_id": strategy_id,
            "version_number": version.version_number,
            "version_kind": version.version_kind,
        },
    )
    _commit(session)
    session.refresh(version)
    return version


@router.post(
    "/strategies/{strategy_id}/versions/{version_id}/review",
    response_model=StrategyVersionRead,
)
def review_strategy_version(
    strategy_id: int,
    version_id: int,
    payload: StrategyVersionReview,
    session: Session = Depends(get_db),
) -> StrategyVersion:
    version = session.scalar(
        select(StrategyVersion).where(
            StrategyVersion.id == version_id,
            StrategyVersion.strategy_id == strategy_id,
        )
    )
    if version is None:
        raise HTTPException(status_code=404, detail="Strategy version not found.")
    allowed_transitions = {
        "unverified": {"approved", "rejected"},
        "approved": {"revoked"},
    }
    if payload.decision not in allowed_transitions.get(version.status, set()):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Cannot transition strategy version from {version.status} to {payload.decision}."
            ),
        )
    previous_status = version.status
    version.status = payload.decision
    append_audit(
        session,
        actor=payload.reviewer,
        action=f"strategy_version.{payload.decision}",
        entity_type="strategy_version",
        entity_id=version.id,
        details={
            "strategy_id": strategy_id,
            "version_number": version.version_number,
            "previous_status": previous_status,
            "new_status": payload.decision,
            "rationale": payload.rationale,
        },
    )
    _commit(session)
    session.refresh(version)
    return version


@router.get("/video-events", response_model=list[VideoEventRead])
def list_video_events(session: Session = Depends(get_db)) -> list[VideoEvent]:
    return list(session.scalars(select(VideoEvent).order_by(VideoEvent.id.desc())).all())


@router.post("/video-events", response_model=VideoEventRead, status_code=status.HTTP_201_CREATED)
def create_video_event(payload: VideoEventCreate, session: Session = Depends(get_db)) -> VideoEvent:
    event = VideoEvent(**payload.model_dump())
    session.add(event)
    _flush(session)
    append_audit(
        session,
        actor="local-user",
        action="video_event.detected",
        entity_type="video_event",
        entity_id=event.id,
        details={"video_id": event.video_id, "event_type": event.event_type},
    )
    _commit(session)
    session.refresh(event)
    return event


@router.get("/audit-logs", response_model=list[AuditLogRead])
def list_audit_logs(session: Session = Depends(get_db)) -> list[AuditLog]:
    return list(session.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(500)).all())


@router.get("/audit-logs/verify", tags=["audit"])
def verify_audit_logs(session: Session = Depends(get_db)) -> dict:
    return verify_audit_chain(session)


@router.post("/videos/upload", response_model=VideoRead, status_code=status.HTTP_201_CREATED)
def upload_video(
    response: Response,
    file: UploadFile = File(...),
    session: Session = Depends(get_db),
) -> Video:
    storage = VideoStorage()
    stored = None

    def reuse_existing_video(existing_video: Video) -> Video:
        job, _ = enqueue_video_processing(session, existing_video.id, retry_failed=True)
        metadata = dict(existing_video.metadata_json or {})
        metadata["processing_job_id"] = job.id
        metadata["duplicate_upload_deduplicated"] = True
        existing_video.metadata_json = metadata
        append_audit(
            session,
            actor="local-user",
            action="video.duplicate_upload_deduplicated",
            entity_type="video",
            entity_id=existing_video.id,
            details={"sha256": existing_video.sha256, "processing_job_id": job.id},
        )
        _commit(session)
        if stored is not None:
            stored.path.unlink(missing_ok=True)
        session.refresh(existing_video)
        response.status_code = 200
        return existing_video

    try:
        stored = storage.save_stream(file.file, file.filename)
        media_probe = validate_video_file(stored.path)
        existing_video = session.scalar(
            select(Video).where(Video.sha256 == stored.sha256).order_by(Video.id).limit(1)
        )
        if existing_video is not None:
            return reuse_existing_video(existing_video)

        clean_name = (file.filename or "uploaded-video").replace("\\", "/").rsplit("/", 1)[-1]
        source = VideoSource(
            source_type="upload",
            source_uri=f"upload-sha256://{stored.sha256}",
            title=clean_name[:512],
            metadata_json={
                "original_filename": clean_name,
                "storage_uri": stored.uri,
                "content_sha256": stored.sha256,
                "media_probe": media_probe,
            },
        )
        video = Video(
            source_id=0,
            title=clean_name[:512],
            status="stored",
            duration_ms=media_probe["duration_ms"],
            storage_uri=stored.uri,
            sha256=stored.sha256,
            metadata_json={
                "ingestion": {
                    "status": "stored",
                    "size_bytes": stored.size_bytes,
                    "sha256": stored.sha256,
                    "media_validation": "passed",
                },
                "media_probe": media_probe,
            },
        )
        try:
            with session.begin_nested():
                session.add(source)
                session.flush()
                video.source_id = source.id
                session.add(video)
                session.flush()
                job, _ = enqueue_video_processing(session, video.id)
                video_metadata = dict(video.metadata_json or {})
                video_metadata["processing_job_id"] = job.id
                video.metadata_json = video_metadata
                append_audit(
                    session,
                    actor="local-user",
                    action="video.uploaded",
                    entity_type="video",
                    entity_id=video.id,
                    details={
                        "source_id": source.id,
                        "size_bytes": stored.size_bytes,
                        "sha256": stored.sha256,
                        "processing_job_id": job.id,
                    },
                )
        except IntegrityError as exc:
            existing_video = session.scalar(
                select(Video).where(Video.sha256 == stored.sha256).order_by(Video.id).limit(1)
            )
            if existing_video is None:
                raise HTTPException(
                    status_code=409,
                    detail="An upload with this content identity is being registered.",
                ) from exc
            return reuse_existing_video(existing_video)

        _commit(session)
        session.refresh(video)
        return video
    except UnsupportedVideoTypeError as exc:
        session.rollback()
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except VideoTooLargeError as exc:
        session.rollback()
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except InsufficientStorageError as exc:
        session.rollback()
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    except VideoStorageError as exc:
        session.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FFmpegUnavailableError as exc:
        session.rollback()
        if stored is not None:
            stored.path.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except MediaProcessingError as exc:
        session.rollback()
        if stored is not None:
            stored.path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        session.rollback()
        if stored is not None:
            stored.path.unlink(missing_ok=True)
        raise
    finally:
        file.file.close()


@router.post("/videos/from-url", response_model=VideoRead, status_code=status.HTTP_201_CREATED)
def ingest_video_from_url(
    payload: VideoURLIngestRequest,
    response: Response,
    session: Session = Depends(get_db),
) -> Video:
    """Download a supported public video URL, then enqueue the normal full pipeline."""
    parsed = urlsplit(payload.url)
    host = (parsed.hostname or "").lower().rstrip(".")
    allowed_hosts = ("youtube.com", "youtu.be")
    if (
        parsed.scheme != "https"
        or not host
        or parsed.username is not None
        or parsed.password is not None
        or not any(host == domain or host.endswith(f".{domain}") for domain in allowed_hosts)
    ):
        raise HTTPException(
            status_code=422,
            detail="Only public HTTPS YouTube and youtu.be video URLs are supported.",
        )

    try:
        import yt_dlp
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "URL ingestion requires the optional youtube dependencies. "
                "Install with: pip install -e '.[youtube]'"
            ),
        ) from exc

    max_bytes = get_settings().max_video_upload_mb * 1024 * 1024
    try:
        with tempfile.TemporaryDirectory(prefix="trading-video-url-") as temp_dir:
            output_template = str(Path(temp_dir) / "source.%(ext)s")
            options = {
                "format": "bv*+ba/b",
                "outtmpl": output_template,
                "merge_output_format": "mp4",
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
                "max_filesize": max_bytes,
                "overwrites": True,
            }
            with yt_dlp.YoutubeDL(options) as downloader:
                info = downloader.extract_info(payload.url, download=True)
                title = str(info.get("title") or "video")[:180]
            candidates = [
                path
                for path in Path(temp_dir).iterdir()
                if path.is_file() and path.suffix.lower() in ALLOWED_VIDEO_SUFFIXES
            ]
            if not candidates:
                raise HTTPException(
                    status_code=422,
                    detail="The video URL did not produce a supported media file.",
                )
            downloaded = max(candidates, key=lambda path: path.stat().st_size)
            with downloaded.open("rb") as stream:
                upload = UploadFile(filename=f"{title}{downloaded.suffix}", file=stream)
                return upload_video(response, upload, session)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Could not download the supplied video URL: {type(exc).__name__}.",
        ) from exc


@router.post("/videos/{video_id}/probe")
def probe_stored_video(video_id: int, session: Session = Depends(get_db)) -> dict:
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    if not video.storage_uri:
        raise HTTPException(status_code=409, detail="Video has no local storage file.")

    try:
        path = VideoStorage().resolve_uri(video.storage_uri)
        metadata = probe_video(path)
    except FFmpegUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (VideoStorageError, MediaProcessingError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    video.duration_ms = metadata["duration_ms"] or video.duration_ms
    updated_metadata = dict(video.metadata_json or {})
    updated_metadata["media_probe"] = metadata
    video.metadata_json = updated_metadata
    append_audit(
        session,
        actor="local-user",
        action="video.probed",
        entity_type="video",
        entity_id=video.id,
        details={"duration_ms": metadata["duration_ms"]},
    )
    _commit(session)
    return {"video_id": video.id, **metadata}


@router.post("/videos/{video_id}/extract-frames")
def extract_video_frames(
    video_id: int,
    fps: float = Query(default=0.2, ge=0.01, le=2.0),
    max_frames: int = Query(default=500, ge=1, le=5000),
    session: Session = Depends(get_db),
) -> dict:
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    if not video.storage_uri:
        raise HTTPException(status_code=409, detail="Video has no local storage file.")

    storage = VideoStorage()
    try:
        source_path = storage.resolve_uri(video.storage_uri)
        output_dir = storage.root / "processed" / f"video_{video.id}" / "frames"
        frame_paths = extract_frames(source_path, output_dir, fps=fps, max_frames=max_frames)
        try:
            source_pts = probe_frame_pts(source_path)
            timeline = build_frame_timeline(
                source_pts,
                fps=fps,
                frame_count=len(frame_paths),
                filenames=[path.name for path in frame_paths],
            )
        except (FFmpegUnavailableError, MediaProcessingError, ValueError) as exc:
            timeline = build_estimated_frame_timeline(
                fps=fps,
                frame_count=len(frame_paths),
                filenames=[path.name for path in frame_paths],
                reason=str(exc),
            )
        write_frame_timeline(output_dir / "frame_timeline.json", timeline)
    except FFmpegUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (VideoStorageError, MediaProcessingError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    relative_dir = output_dir.relative_to(storage.root).as_posix()
    updated_metadata = dict(video.metadata_json or {})
    updated_metadata["frame_extraction"] = {
        "status": "completed",
        "fps": fps,
        "max_frames": max_frames,
        "frame_count": len(frame_paths),
        "output_dir": relative_dir,
        "timestamp_basis": timeline["timestamp_basis"],
        "source_pts_mapping": {
            "status": (
                "unavailable"
                if timeline["mapping_method"] == "cfr_index_estimate_fallback"
                else "completed"
                if timeline["review_count"] == 0
                else "completed_needs_review"
            ),
            "mapping_method": timeline["mapping_method"],
            "mapped_count": timeline["mapped_count"],
            "review_count": timeline["review_count"],
            "mapping_coverage": timeline["mapping_coverage"],
            "timeline_file": "frame_timeline.json",
            "mapping_error": timeline.get("mapping_error"),
        },
    }
    video.metadata_json = updated_metadata
    append_audit(
        session,
        actor="local-user",
        action="video.frames_extracted",
        entity_type="video",
        entity_id=video.id,
        details={"frame_count": len(frame_paths), "fps": fps},
    )
    _commit(session)
    return {
        "video_id": video.id,
        "frame_count": len(frame_paths),
        "output_dir": relative_dir,
        "frames": [
            {
                "file": path.name,
                "timestamp_ms": timeline["records"][index]["timestamp_ms"],
                "timestamp_basis": timeline["timestamp_basis"],
                "pts_mapping_status": timeline["records"][index]["mapping_status"],
                "pts_mapping_delta_ms": timeline["records"][index]["mapping_delta_ms"],
            }
            for index, path in enumerate(frame_paths)
        ],
    }


@router.post("/videos/{video_id}/inspect-frames")
def inspect_video_frames(
    video_id: int,
    max_frames: int = Query(default=100, ge=1, le=500),
    session: Session = Depends(get_db),
) -> dict:
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")

    extraction = (video.metadata_json or {}).get("frame_extraction")
    if not extraction or not extraction.get("output_dir"):
        raise HTTPException(status_code=409, detail="Extract video frames before inspecting them.")

    storage = VideoStorage()
    frame_dir = (storage.root / extraction["output_dir"]).resolve()
    if frame_dir == storage.root or storage.root not in frame_dir.parents:
        raise HTTPException(status_code=422, detail="Invalid frame directory metadata.")
    if not frame_dir.is_dir():
        raise HTTPException(status_code=404, detail="Extracted frame directory was not found.")

    frame_paths = sorted(frame_dir.glob("frame_*.jpg"))[:max_frames]
    try:
        results = []
        for frame_path in frame_paths:
            try:
                results.append({"file": frame_path.name, **inspect_frame(frame_path)})
            except FrameReadError as exc:
                results.append({"file": frame_path.name, "error": str(exc)})
    except OpenCVUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    updated_metadata = dict(video.metadata_json or {})
    updated_metadata["frame_inspection"] = {
        "inspected_count": len(results),
        "max_frames": max_frames,
    }
    video.metadata_json = updated_metadata
    append_audit(
        session,
        actor="local-user",
        action="video.frames_inspected",
        entity_type="video",
        entity_id=video.id,
        details={"inspected_count": len(results)},
    )
    _commit(session)
    return {"video_id": video.id, "inspected_count": len(results), "frames": results}


@router.post("/videos/{video_id}/detect-events")
def detect_video_events(
    video_id: int,
    max_frames: int = Query(default=5000, ge=1, le=5000),
    session: Session = Depends(get_db),
) -> dict:
    """Detect and persist visual-change candidates from previously extracted frames."""
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")

    extraction = (video.metadata_json or {}).get("frame_extraction")
    if not extraction or not extraction.get("output_dir"):
        raise HTTPException(status_code=409, detail="Extract video frames before detecting events.")
    fps = extraction.get("fps")
    if not isinstance(fps, (int, float)) or fps <= 0:
        raise HTTPException(status_code=409, detail="Frame extraction metadata has no valid FPS.")

    storage = VideoStorage()
    frame_dir = (storage.root / extraction["output_dir"]).resolve()
    if frame_dir == storage.root or storage.root not in frame_dir.parents:
        raise HTTPException(status_code=422, detail="Invalid frame directory metadata.")
    if not frame_dir.is_dir():
        raise HTTPException(status_code=404, detail="Extracted frame directory was not found.")

    try:
        result = detect_visual_events(
            frame_dir,
            fps=float(fps),
            max_frames=max_frames,
            frame_timestamps_ms=load_frame_timestamps(frame_dir),
        )
    except EventDetectionUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except EventFrameReadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    generated_types = (
        "visual_change_candidate",
        "scene_change_candidate",
        "chart_viewport_shift_candidate",
    )
    session.execute(
        delete(VideoEvent).where(
            VideoEvent.video_id == video.id,
            VideoEvent.event_type.in_(generated_types),
            VideoEvent.payload["detector"].as_string() == "opencv_frame_difference_v1",
        )
    )
    for item in result["events"]:
        session.add(
            VideoEvent(
                video_id=video.id,
                event_type=item["event_type"],
                timestamp_ms=item["timestamp_ms"],
                description=item["description"],
                payload=item["payload"],
                confidence=None,
            )
        )

    updated_metadata = dict(video.metadata_json or {})
    updated_metadata["visual_event_detection"] = {
        "status": "completed",
        "detector": result["detector"],
        "processed_frame_count": result["processed_frame_count"],
        "duplicate_frame_count": result["duplicate_frame_count"],
        "candidate_event_count": result["candidate_event_count"],
        "thresholds": result["thresholds"],
    }
    video.metadata_json = updated_metadata
    append_audit(
        session,
        actor="local-user",
        action="video.visual_events_detected",
        entity_type="video",
        entity_id=video.id,
        details={
            "processed_frame_count": result["processed_frame_count"],
            "candidate_event_count": result["candidate_event_count"],
            "duplicate_frame_count": result["duplicate_frame_count"],
            "detector": result["detector"],
        },
    )
    _commit(session)
    return {"video_id": video.id, **result}


@router.post("/videos/{video_id}/analyze-chart-frame/{frame_index}")
def analyze_video_chart_frame(
    video_id: int,
    frame_index: int,
    session: Session = Depends(get_db),
) -> dict:
    """OCR one previously extracted frame and persist raw chart-text observations."""
    if frame_index < 1:
        raise HTTPException(status_code=422, detail="frame_index must be at least 1.")

    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")

    extraction = (video.metadata_json or {}).get("frame_extraction")
    if not extraction or not extraction.get("output_dir"):
        raise HTTPException(status_code=409, detail="Extract video frames before chart OCR.")
    fps = extraction.get("fps")
    if not isinstance(fps, (int, float)) or fps <= 0:
        raise HTTPException(status_code=409, detail="Frame extraction metadata has no valid FPS.")

    storage = VideoStorage()
    frame_dir = (storage.root / extraction["output_dir"]).resolve()
    if frame_dir == storage.root or storage.root not in frame_dir.parents:
        raise HTTPException(status_code=422, detail="Invalid frame directory metadata.")
    frame_path = (frame_dir / f"frame_{frame_index:06d}.jpg").resolve()
    if frame_path.parent != frame_dir:
        raise HTTPException(status_code=422, detail="Invalid frame path.")
    if not frame_path.is_file():
        raise HTTPException(status_code=404, detail="Extracted frame was not found.")

    try:
        result = analyze_chart_frame(frame_path)
    except ChartOCRUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ChartFrameReadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    timestamp_info = load_frame_timestamp(frame_dir, frame_index) or {
        "timestamp_ms": round((frame_index - 1) * 1000 / float(fps)),
        "timestamp_basis": "constant_rate_playback_estimate",
        "pts_mapping_status": "not_available",
        "pts_mapping_delta_ms": None,
    }
    timestamp_ms = timestamp_info["timestamp_ms"]
    session.execute(
        delete(VideoEvent).where(
            VideoEvent.video_id == video.id,
            VideoEvent.event_type == "chart_ocr_observation",
            VideoEvent.payload["detector"].as_string() == "tesseract_chart_ocr_v1",
            VideoEvent.payload["frame_index"].as_integer() == frame_index,
        )
    )
    event = VideoEvent(
        video_id=video.id,
        event_type="chart_ocr_observation",
        timestamp_ms=timestamp_ms,
        description=(result["raw_text"][:1000] or "No readable chart text detected."),
        payload={
            "detector": "tesseract_chart_ocr_v1",
            "frame_index": frame_index,
            **result,
            **timestamp_info,
        },
        confidence=None,
    )
    session.add(event)

    updated_metadata = dict(video.metadata_json or {})
    updated_metadata["chart_ocr"] = {
        "status": "partial",
        "engine": "tesseract",
        "last_frame_index": frame_index,
        "last_analyzed_at_ms": timestamp_ms,
    }
    video.metadata_json = updated_metadata
    append_audit(
        session,
        actor="local-user",
        action="video.chart_frame_ocr",
        entity_type="video",
        entity_id=video.id,
        details={
            "frame_index": frame_index,
            "timestamp_ms": timestamp_ms,
            "word_count": result["word_count"],
        },
    )
    _commit(session)
    return {
        "video_id": video.id,
        "event_id": event.id,
        "timestamp_ms": timestamp_ms,
        **timestamp_info,
        **result,
        "evidence_status": "unverified",
    }


@router.post("/videos/{video_id}/analyze-chart-frame/{frame_index}/calibrated")
def analyze_calibrated_chart_frame(
    video_id: int,
    frame_index: int,
    calibration: dict = Body(...),
    session: Session = Depends(get_db),
) -> dict:
    """Run full chart extraction for one sampled frame with explicit broker calibration."""
    if frame_index < 1:
        raise HTTPException(status_code=422, detail="frame_index must be at least 1.")
    required = ("broker", "symbol", "timeframe_seconds", "price_axis_anchors", "time_axis_anchors")
    missing = [key for key in required if key not in calibration]
    if missing:
        raise HTTPException(status_code=422, detail={"missing_calibration_fields": missing})

    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    extraction = (video.metadata_json or {}).get("frame_extraction")
    if not extraction or not extraction.get("output_dir"):
        raise HTTPException(status_code=409, detail="Extract video frames before chart analysis.")

    storage = VideoStorage()
    frame_dir = (storage.root / extraction["output_dir"]).resolve()
    if frame_dir == storage.root or storage.root not in frame_dir.parents:
        raise HTTPException(status_code=422, detail="Invalid frame directory metadata.")
    frame_path = (frame_dir / f"frame_{frame_index:06d}.jpg").resolve()
    if frame_path.parent != frame_dir:
        raise HTTPException(status_code=422, detail="Invalid frame path.")
    if not frame_path.is_file():
        raise HTTPException(status_code=404, detail="Extracted frame was not found.")

    broker_candles = calibration.get("broker_candles")
    if broker_candles is not None and not isinstance(broker_candles, list):
        raise HTTPException(status_code=422, detail="broker_candles must be a list.")
    fps = extraction.get("fps")
    if not isinstance(fps, (int, float)) or isinstance(fps, bool) or fps <= 0:
        raise HTTPException(status_code=409, detail="Frame extraction metadata has no valid FPS.")
    timestamp_info = load_frame_timestamp(frame_dir, frame_index) or {
        "timestamp_ms": round((frame_index - 1) * 1000 / float(fps)),
        "timestamp_basis": "constant_rate_playback_estimate",
        "pts_mapping_status": "not_available",
        "pts_mapping_delta_ms": None,
    }
    timestamp_ms = timestamp_info["timestamp_ms"]
    evidence_dir = storage.root / "processed" / f"video_{video.id}" / "chart_evidence"
    evidence_path = evidence_dir / f"frame_{frame_index:06d}.json"

    try:
        result = analyze_chart_image(
            str(frame_path),
            roi=calibration.get("roi"),
            price_axis_anchors=calibration["price_axis_anchors"],
            time_axis_anchors=calibration["time_axis_anchors"],
            timeframe_seconds=calibration["timeframe_seconds"],
            color_direction_map=calibration.get("color_direction_map"),
            mt5_candles=broker_candles,
            price_tolerance=calibration.get("price_tolerance"),
            evidence_path=str(evidence_path),
            provenance={
                "video_id": video.id,
                "frame_index": frame_index,
                "video_timestamp_ms": timestamp_ms,
                "broker": calibration["broker"],
                "symbol": calibration["symbol"],
                "timeframe_seconds": calibration["timeframe_seconds"],
                "calibration_id": calibration.get("calibration_id"),
                "timestamp_basis": timestamp_info["timestamp_basis"],
                "pts_mapping_status": timestamp_info.get("pts_mapping_status"),
            },
        )
    except (ChartMappingError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(
            status_code=503, detail="Chart vision dependencies are unavailable."
        ) from exc

    session.execute(
        delete(VideoEvent).where(
            VideoEvent.video_id == video.id,
            VideoEvent.event_type == "chart_pipeline_observation",
            VideoEvent.payload["frame_index"].as_integer() == frame_index,
        )
    )
    event = VideoEvent(
        video_id=video.id,
        event_type="chart_pipeline_observation",
        timestamp_ms=timestamp_ms,
        description=f"Chart analysis {result['status']} for {calibration['symbol']}",
        payload={
            "frame_index": frame_index,
            "broker": calibration["broker"],
            "symbol": calibration["symbol"],
            "calibration_id": calibration.get("calibration_id"),
            **timestamp_info,
            "result": result,
        },
        confidence=None,
    )
    session.add(event)
    updated = dict(video.metadata_json or {})
    updated["chart_pipeline"] = {
        "status": result["status"],
        "last_frame_index": frame_index,
        "broker": calibration["broker"],
        "symbol": calibration["symbol"],
        "calibration_id": calibration.get("calibration_id"),
        "evidence_path": evidence_path.relative_to(storage.root).as_posix(),
    }
    video.metadata_json = updated
    append_audit(
        session,
        actor="local-user",
        action="video.chart_pipeline_analyzed",
        entity_type="video",
        entity_id=video.id,
        details={
            "frame_index": frame_index,
            "status": result["status"],
            "broker": calibration["broker"],
            "symbol": calibration["symbol"],
        },
    )
    _commit(session)
    return {
        "video_id": video.id,
        "event_id": event.id,
        "frame_index": frame_index,
        "timestamp_ms": timestamp_ms,
        **timestamp_info,
        **result,
    }


@router.get("/videos/{video_id}/timeline")
def get_video_timeline(video_id: int, session: Session = Depends(get_db)) -> dict:
    """Merge visual video events and timestamped speech into one source-relative timeline."""
    import json

    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")

    metadata = video.metadata_json or {}
    storage = VideoStorage()
    transcript_meta = metadata.get("transcription") or {}
    transcript_relative_path = transcript_meta.get("transcript_path")
    transcript_status = transcript_meta.get("status", "not_started")
    speech_segments: list[dict] = []

    if transcript_relative_path:
        transcript_path = (storage.root / transcript_relative_path).resolve()
        if storage.root not in transcript_path.parents or transcript_path == storage.root:
            raise HTTPException(status_code=422, detail="Invalid transcript path metadata.")
        if transcript_path.is_file():
            try:
                transcript_data = json.loads(transcript_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise HTTPException(
                    status_code=422, detail="Transcript file is unreadable."
                ) from exc
            raw_segments = transcript_data.get("segments", [])
            if not isinstance(raw_segments, list):
                raise HTTPException(status_code=422, detail="Transcript segments must be a list.")
            for index, segment in enumerate(raw_segments):
                if not isinstance(segment, dict):
                    continue
                start_ms = segment.get("start_ms")
                end_ms = segment.get("end_ms")
                text_value = segment.get("text")
                if (
                    not isinstance(start_ms, int)
                    or not isinstance(end_ms, int)
                    or start_ms < 0
                    or end_ms < start_ms
                    or not isinstance(text_value, str)
                    or not text_value.strip()
                ):
                    continue
                speech_segments.append(
                    {
                        "source_kind": "speech",
                        "event_type": "speech_segment",
                        "timestamp_ms": start_ms,
                        "end_timestamp_ms": end_ms,
                        "text": text_value.strip(),
                        "evidence_status": "unverified",
                        "confidence": None,
                        "source_reference": {
                            "transcript_path": transcript_relative_path,
                            "segment_index": index,
                            "language": transcript_data.get("language", video.language),
                        },
                        "payload": {
                            "avg_logprob": segment.get("avg_logprob"),
                            "no_speech_prob": segment.get("no_speech_prob"),
                        },
                    }
                )
            transcript_status = "completed"
        else:
            transcript_status = "missing_file"
    elif transcript_status == "completed":
        transcript_status = "missing_file"

    visual_events = list(
        session.scalars(
            select(VideoEvent)
            .where(VideoEvent.video_id == video.id)
            .order_by(VideoEvent.timestamp_ms, VideoEvent.id)
        ).all()
    )
    timeline_items = speech_segments + [
        {
            "source_kind": "visual",
            "event_type": event.event_type,
            "timestamp_ms": event.timestamp_ms,
            "end_timestamp_ms": event.end_timestamp_ms,
            "text": event.description,
            "evidence_status": (
                "unverified"
                if (event.payload or {}).get("trading_interpretation") == "unverified"
                else "recorded"
            ),
            "confidence": event.confidence,
            "source_reference": {
                "video_event_id": event.id,
                "video_id": video.id,
            },
            "payload": event.payload or {},
        }
        for event in visual_events
    ]
    timeline_items.sort(
        key=lambda item: (
            item["timestamp_ms"],
            0 if item["source_kind"] == "visual" else 1,
            item["source_reference"].get(
                "video_event_id", item["source_reference"].get("segment_index", 0)
            ),
        )
    )

    return {
        "video_id": video.id,
        "title": video.title,
        "duration_ms": video.duration_ms,
        "timeline_basis": "video_playback_time",
        "frame_timestamp_mapping": (
            (metadata.get("frame_extraction") or {}).get("source_pts_mapping")
        ),
        "timeline_status": (
            "ready"
            if transcript_status == "completed" and visual_events
            else "partial"
            if timeline_items or transcript_status == "completed"
            else "waiting_for_sources"
        ),
        "sources": {
            "speech": {
                "status": transcript_status,
                "segment_count": len(speech_segments),
                "language": video.language,
            },
            "visual": {
                "status": "available" if visual_events else "not_detected",
                "event_count": len(visual_events),
            },
        },
        "item_count": len(timeline_items),
        "items": timeline_items,
        "interpretation_note": (
            "Speech and visual changes are raw evidence only. They are not verified trade "
            "actions or trading signals until aligned with chart and broker-market data."
        ),
    }


@router.post("/videos/{video_id}/transcribe")
def transcribe_stored_video(
    video_id: int,
    model_size: str | None = Query(
        default=None,
        pattern="^(tiny|base|small|medium|large-v3)$",
    ),
    language: str | None = Query(default=None, min_length=2, max_length=16),
    session: Session = Depends(get_db),
) -> dict:
    """HTTP adapter for local transcription; business logic lives in the video service."""
    from trading_intelligence.core.settings import get_settings
    from trading_intelligence.video.transcription import transcribe_video

    settings = get_settings()
    return transcribe_video(
        video_id,
        session,
        model_size=model_size or settings.speech_model_size,
        language=language,
    )


@router.post("/videos/{video_id}/analyze-transcript")
def analyze_stored_transcript(video_id: int, session: Session = Depends(get_db)) -> dict:
    """Extract trading-term candidates from an existing transcript without rerunning Whisper."""
    import json

    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")

    transcription_meta = (video.metadata_json or {}).get("transcription") or {}
    relative_path = transcription_meta.get("transcript_path")
    if not relative_path:
        raise HTTPException(
            status_code=409,
            detail="Transcribe the video before transcript analysis.",
        )

    storage = VideoStorage()
    transcript_path = (storage.root / relative_path).resolve()
    if storage.root not in transcript_path.parents or transcript_path == storage.root:
        raise HTTPException(status_code=422, detail="Invalid transcript path metadata.")
    if not transcript_path.is_file():
        raise HTTPException(status_code=404, detail="Transcript file was not found.")

    try:
        transcript_data = json.loads(transcript_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Transcript file is unreadable.") from exc
    raw_segments = transcript_data.get("segments")
    if not isinstance(raw_segments, list):
        raise HTTPException(status_code=422, detail="Transcript segments must be a list.")

    result = analyze_transcript(raw_segments)
    result["video_id"] = video.id
    result["source_transcript_path"] = relative_path
    result["source_language"] = transcript_data.get("language", video.language)

    analysis_path = transcript_path.parent / "transcript_analysis.json"
    write_json_atomic(analysis_path, result)

    updated_metadata = dict(video.metadata_json or {})
    updated_metadata["transcript_analysis"] = {
        "status": "completed",
        "analyzer": result["analyzer"],
        "segment_count": result["segment_count"],
        "review_required_segment_count": result["review_required_segment_count"],
        "analysis_path": analysis_path.relative_to(storage.root).as_posix(),
    }
    video.metadata_json = updated_metadata
    append_audit(
        session,
        actor="local-user",
        action="video.transcript_analyzed",
        entity_type="video",
        entity_id=video.id,
        details={
            "segment_count": result["segment_count"],
            "review_required_segment_count": result["review_required_segment_count"],
            "terminology_counts": result["terminology_counts"],
        },
    )
    _commit(session)
    return result
