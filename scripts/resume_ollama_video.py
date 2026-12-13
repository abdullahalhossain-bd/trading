"""Resume failed Ollama vision calls for an already-processed video.

This utility deliberately does not invoke the video pipeline, downloader, or ASR.
It reads existing zone_analysis chunk checkpoints and retries only frames whose
previous Ollama request failed. Each successful frame is checkpointed immediately.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from trading_intelligence.core.settings import get_settings
from trading_intelligence.video.storage import VideoStorage
from trading_intelligence.video.zone_intelligence import analyze_frame_zones

logger = logging.getLogger("resume_ollama_video")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        prefix=f".{path.stem}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _check_ollama(base_url: str, required_model: str) -> None:
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/tags",
        headers={"Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Ollama health check failed: {exc}") from exc
    available = {
        item.get("name")
        for item in payload.get("models", [])
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }
    if required_model not in available:
        raise RuntimeError(
            f"Required vision model {required_model!r} is missing. "
            f"Models reported by Ollama: {sorted(available)}"
        )


def _frame_index(frame: dict[str, Any]) -> int:
    name = str(frame.get("frame") or "")
    match = re.fullmatch(r"frame_(\d+)\.jpe?g", name, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Invalid frame filename in checkpoint: {name!r}")
    return int(match.group(1))


def _refresh_summary(document: dict[str, Any]) -> None:
    frames = document.get("frames")
    if not isinstance(frames, list):
        raise ValueError("Chunk checkpoint has no frames list.")
    statuses = [item.get("ai_status") for item in frames if isinstance(item, dict)]
    summary = dict(document.get("summary") or {})
    summary.update(
        {
            "ai_frames_sent": sum(
                status in {"sent_and_completed", "sent_but_failed"} for status in statuses
            ),
            "ai_frames_completed": statuses.count("sent_and_completed"),
            "ai_frames_failed": statuses.count("sent_but_failed"),
            "ai_frames_not_sent": statuses.count("not_sent"),
            "ai_frames_reused_from_memory": statuses.count("reused_from_memory"),
            "zones_detected": sum(
                len(item.get("zones", []))
                for item in frames
                if isinstance(item, dict) and isinstance(item.get("zones"), list)
            ),
        }
    )
    document["summary"] = summary


def _retry_frame(
    frame: dict[str, Any],
    *,
    frame_dir: Path,
    video_id: int,
    model: str,
    base_url: str,
    timeout_seconds: float,
    max_retries: int,
) -> dict[str, Any]:
    frame_name = str(frame.get("frame") or "")
    image_path = frame_dir / frame_name
    if not image_path.is_file():
        raise FileNotFoundError(f"Source frame is missing: {image_path}")
    index = _frame_index(frame)
    latest = dict(frame)
    for attempt in range(1, max_retries + 2):
        result = analyze_frame_zones(
            image_path,
            model=model,
            api_key="",
            backend="ollama",
            ollama_base_url=base_url,
            timeout_seconds=timeout_seconds,
            allow_ai=True,
            video_id=video_id,
            frame_index=index,
        )
        latest.update(result)
        latest["resume_attempts"] = attempt
        if result.get("ai_status") == "sent_and_completed":
            latest.pop("ai_error", None)
            return latest
        if attempt <= max_retries:
            delay = min(2 ** (attempt - 1), 8)
            logger.warning(
                "Frame %s failed on attempt %s/%s: %s; retrying in %ss",
                frame_name,
                attempt,
                max_retries + 1,
                result.get("ai_error", "unknown error"),
                delay,
            )
            time.sleep(delay)
    return latest


def resume_video(video_id: int, max_retries: int) -> dict[str, int]:
    settings = get_settings()
    base_url = settings.ollama_base_url.strip()
    model = settings.ollama_vision_model.strip()
    if not base_url or not model:
        raise RuntimeError("OLLAMA_BASE_URL and OLLAMA_VISION_MODEL must be configured.")
    _check_ollama(base_url, model)

    root = VideoStorage().root
    video_dir = root / "processed" / f"video_{video_id}"
    frame_dir = video_dir / "frames"
    zone_dir = video_dir / "zone_analysis"
    if not frame_dir.is_dir() or not zone_dir.is_dir():
        raise FileNotFoundError(
            f"Expected existing frames and zone checkpoints under {video_dir}"
        )

    chunk_files = sorted(zone_dir.glob("chunk_*.json"))
    if not chunk_files:
        raise FileNotFoundError(f"No chunk_*.json checkpoints found in {zone_dir}")

    totals = {"chunks": len(chunk_files), "frames_retried": 0, "frames_completed": 0,
              "frames_failed": 0, "frames_skipped": 0}
    for chunk_path in chunk_files:
        document = _read_json(chunk_path)
        if int(document.get("video_id", -1)) != video_id:
            raise ValueError(f"Video ID mismatch in {chunk_path}")
        frames = document.get("frames")
        if not isinstance(frames, list):
            raise ValueError(f"Missing frames list in {chunk_path}")

        changed = False
        for position, old_frame in enumerate(frames):
            if not isinstance(old_frame, dict):
                continue
            status = old_frame.get("ai_status")
            if status == "sent_and_completed" or status == "reused_from_memory":
                totals["frames_skipped"] += 1
                continue
            if status != "sent_but_failed":
                totals["frames_skipped"] += 1
                continue

            totals["frames_retried"] += 1
            try:
                new_frame = _retry_frame(
                    old_frame,
                    frame_dir=frame_dir,
                    video_id=video_id,
                    model=model,
                    base_url=base_url,
                    timeout_seconds=settings.video_muse_timeout_seconds,
                    max_retries=max_retries,
                )
            except Exception as exc:
                new_frame = dict(old_frame)
                new_frame["ai_status"] = "sent_but_failed"
                new_frame["ai_error"] = f"{type(exc).__name__}: {exc}"[:400]
                new_frame["resume_error"] = True
            frames[position] = new_frame
            changed = True
            if new_frame.get("ai_status") == "sent_and_completed":
                totals["frames_completed"] += 1
                logger.info("Completed %s", new_frame.get("frame"))
            else:
                totals["frames_failed"] += 1
                logger.error(
                    "Still failed %s: %s",
                    new_frame.get("frame"),
                    new_frame.get("ai_error", "unknown error"),
                )

            # Persist after every frame so an interrupted run resumes safely.
            _refresh_summary(document)
            _write_json_atomic(chunk_path, document)

        if changed:
            _refresh_summary(document)
            _write_json_atomic(chunk_path, document)
        logger.info("Checkpoint updated: %s", chunk_path.name)

    # ASR never produced this artifact for the failed job. Do not launch ASR here.
    transcript_path = video_dir / "audio" / "transcript.json"
    if transcript_path.is_file():
        logger.info(
            "Transcript artifact exists at %s. Transcript interpretation is a separate "
            "Ollama-only step and can be enabled after its analysis artifact is verified.",
            transcript_path,
        )
    else:
        logger.warning(
            "No transcript.json exists for video %s. Transcript Ollama analysis is "
            "not runnable until ASR creates a transcript; this script will not start ASR.",
            video_id,
        )
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Retry only failed Ollama vision frames from saved video checkpoints."
    )
    parser.add_argument("--video-id", type=int, required=True)
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args()
    if args.video_id < 1 or not 0 <= args.max_retries <= 5:
        parser.error("--video-id must be positive and --max-retries must be between 0 and 5")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    totals = resume_video(args.video_id, args.max_retries)
    logger.info("Ollama vision resume finished: %s", totals)
    return 0 if totals["frames_failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
