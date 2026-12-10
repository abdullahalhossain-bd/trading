from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any


class AudioProcessingError(RuntimeError):
    """Raised when FFmpeg cannot extract usable audio."""


def _binary(name: str) -> str:
    binary = shutil.which(name)
    if binary is None:
        raise AudioProcessingError(
            f"{name} was not found on PATH. Install FFmpeg and restart the terminal."
        )
    return binary


def _run(command: list[str], timeout_seconds: int) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioProcessingError(f"FFmpeg operation timed out after {timeout_seconds}s.") from exc
    if result.returncode != 0:
        message = result.stderr.strip() or "FFmpeg media operation failed."
        raise AudioProcessingError(message[-4000:])
    return result


def probe_audio_metadata(video_path: Path, *, timeout_seconds: int = 60) -> dict[str, Any]:
    """Return source/container duration and original audio-stream metadata."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    result = _run(
        [
            _binary("ffprobe"),
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        timeout_seconds,
    )
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise AudioProcessingError("FFprobe returned invalid JSON.") from exc

    streams = payload.get("streams") or []
    audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if not audio_streams:
        raise AudioProcessingError("The source video has no audio stream.")

    def number(value: Any) -> float | None:
        try:
            parsed = float(value)
            return parsed if math.isfinite(parsed) and parsed > 0 else None
        except (TypeError, ValueError):
            return None

    format_info = payload.get("format") or {}
    source_duration = number(format_info.get("duration"))
    stream_metadata = []
    for stream in audio_streams:
        stream_metadata.append(
            {
                "index": stream.get("index"),
                "codec_name": stream.get("codec_name"),
                "codec_long_name": stream.get("codec_long_name"),
                "sample_rate": stream.get("sample_rate"),
                "channels": stream.get("channels"),
                "channel_layout": stream.get("channel_layout"),
                "sample_fmt": stream.get("sample_fmt"),
                "bit_rate": stream.get("bit_rate"),
                "duration": stream.get("duration"),
                "language": (stream.get("tags") or {}).get("language"),
                "title": (stream.get("tags") or {}).get("title"),
                "disposition": stream.get("disposition"),
            }
        )
    audio_duration = number(audio_streams[0].get("duration")) or source_duration or 0.0
    if audio_duration <= 0:
        raise AudioProcessingError("FFprobe could not determine a valid audio duration.")
    return {
        "source": str(path),
        "container": format_info.get("format_name"),
        "source_duration_seconds": source_duration,
        "audio_duration_seconds": audio_duration,
        "audio_stream_count": len(audio_streams),
        "audio_streams": stream_metadata,
        "selected_audio_stream_index": audio_streams[0].get("index"),
    }


def _wav_info(path: Path) -> dict[str, Any]:
    try:
        with wave.open(str(path), "rb") as wav:
            frames = wav.getnframes()
            rate = wav.getframerate()
            channels = wav.getnchannels()
            width = wav.getsampwidth()
    except (wave.Error, OSError) as exc:
        raise AudioProcessingError(f"Extracted audio is not a readable PCM WAV: {exc}") from exc
    if frames <= 0 or rate <= 0:
        raise AudioProcessingError("FFmpeg produced an empty or invalid WAV stream.")
    return {
        "duration_seconds": frames / rate,
        "sample_rate_hz": rate,
        "channels": channels,
        "sample_width_bytes": width,
        "frames": frames,
    }


def _detect_silence(path: Path, *, timeout_seconds: int) -> dict[str, Any]:
    result = _run(
        [
            _binary("ffmpeg"),
            "-nostdin",
            "-hide_banner",
            "-i",
            str(path),
            "-vn",
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ],
        timeout_seconds,
    )
    output = result.stderr
    match = re.search(r"mean_volume:\s*(-?inf|[-+]?\d+(?:\.\d+)?)\s*dB", output)
    peak = re.search(r"max_volume:\s*(-?inf|[-+]?\d+(?:\.\d+)?)\s*dB", output)
    mean_value = match.group(1) if match else None
    peak_value = peak.group(1) if peak else None
    try:
        mean_db = float(mean_value) if mean_value not in {None, "-inf"} else float("-inf")
        peak_db = float(peak_value) if peak_value not in {None, "-inf"} else float("-inf")
    except ValueError:
        mean_db = peak_db = float("-inf")
    silent = (
        mean_db == float("-inf")
        or peak_db == float("-inf")
        or (mean_db <= -80.0 and peak_db <= -60.0)
    )
    if silent:
        raise AudioProcessingError("Extracted audio is silent (no measurable audio energy).")
    return {"mean_volume_db": mean_value, "max_volume_db": peak_value}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def extract_audio(
    video_path: Path,
    output_path: Path,
    *,
    timeout_seconds: int = 3600,
    expected_duration_seconds: float | None = None,
    duration_tolerance_seconds: float = 2.0,
    metadata_path: Path | None = None,
) -> Path:
    """Extract one verified 16 kHz mono PCM WAV and persist source audio metadata.

    FFmpeg decodes the selected source stream directly into the final ASR format;
    it never creates an intermediate lossy audio file. Original codec/stream metadata
    is retained in a sidecar JSON document.
    """
    video_path, output_path = Path(video_path), Path(output_path)
    metadata = probe_audio_metadata(video_path, timeout_seconds=min(timeout_seconds, 120))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.stem + ".partial.wav")
    temporary_path.unlink(missing_ok=True)
    try:
        _run(
            [
                _binary("ffmpeg"),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-map",
                "0:a:0",
                "-vn",
                "-sn",
                "-dn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
                "-y",
                str(temporary_path),
            ],
            timeout_seconds,
        )
        wav_info = _wav_info(temporary_path)
        if (
            wav_info["sample_rate_hz"] != 16000
            or wav_info["channels"] != 1
            or wav_info["sample_width_bytes"] != 2
        ):
            raise AudioProcessingError("Extracted WAV must be 16 kHz mono 16-bit PCM.")
        expected = (
            expected_duration_seconds
            or metadata.get("source_duration_seconds")
            or metadata.get("audio_duration_seconds")
            or wav_info["duration_seconds"]
        )
        difference = abs(wav_info["duration_seconds"] - expected)
        tolerance = max(duration_tolerance_seconds, expected * 0.0005)
        if difference > tolerance:
            raise AudioProcessingError(
                "Extracted audio duration mismatch: "
                f"expected {expected:.3f}s, got {wav_info['duration_seconds']:.3f}s "
                f"(tolerance {tolerance:.3f}s)."
            )
        volume = _detect_silence(temporary_path, timeout_seconds=timeout_seconds)
        temporary_path.replace(output_path)
        metadata.update(
            {
                "extracted": wav_info,
                "duration_difference_seconds": round(difference, 6),
                "silence_check": volume,
                "output_sha256": _sha256(output_path),
                "output_path": str(output_path),
                "output_codec": "pcm_s16le",
                "output_sample_rate_hz": 16000,
                "output_channels": 1,
            }
        )
        sidecar = metadata_path or output_path.with_suffix(".metadata.json")
        _write_json_atomic(sidecar, metadata)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return output_path


def _detect_silence_intervals(
    audio_path: Path, *, timeout_seconds: int = 3600
) -> list[dict[str, float]]:
    """Detect candidate quiet intervals for safer chunk boundaries; never remove audio."""
    result = _run(
        [
            _binary("ffmpeg"),
            "-nostdin",
            "-hide_banner",
            "-i",
            str(audio_path),
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            "silencedetect=noise=-40dB:d=0.35",
            "-f",
            "null",
            "-",
        ],
        timeout_seconds,
    )
    starts = [float(value) for value in re.findall(r"silence_start: ([0-9.]+)", result.stderr)]
    ends = [float(value) for value in re.findall(r"silence_end: ([0-9.]+)", result.stderr)]
    intervals = []
    for index, start in enumerate(starts):
        if index < len(ends) and ends[index] > start:
            intervals.append({"start_seconds": start, "end_seconds": ends[index]})
    return intervals


def _plan_chunk_boundaries(
    duration: float,
    chunk_seconds: int,
    silences: list[dict[str, float]],
    *,
    search_window_seconds: float = 5.0,
) -> list[float]:
    """Move nominal boundaries to nearby silence midpoints without changing timeline."""
    boundaries = [0.0]
    nominal = float(chunk_seconds)
    while nominal < duration:
        candidates = [
            (item["start_seconds"] + item["end_seconds"]) / 2
            for item in silences
            if item["end_seconds"] > item["start_seconds"]
            and abs((item["start_seconds"] + item["end_seconds"]) / 2 - nominal)
            <= search_window_seconds
        ]
        chosen = min(candidates, key=lambda value: abs(value - nominal)) if candidates else nominal
        lower = boundaries[-1] + max(15.0, chunk_seconds * 0.5)
        upper = duration - min(15.0, chunk_seconds * 0.5)
        if lower < upper:
            chosen = min(max(chosen, lower), upper)
            boundaries.append(chosen)
        nominal += chunk_seconds
    boundaries.append(duration)
    return boundaries


def extract_audio_chunks(
    video_path: Path,
    output_dir: Path,
    *,
    chunk_seconds: int = 300,
    timeout_seconds: int = 3600,
    duration_tolerance_seconds: float = 2.0,
    overlap_seconds: float = 0.5,
    silence_aware: bool = True,
    silence_search_window_seconds: float = 5.0,
) -> dict[str, Any]:
    """Extract persistent WAV chunks with optional overlap and silence-aware boundaries."""
    if not 30 <= chunk_seconds <= 1800:
        raise ValueError("chunk_seconds must be between 30 and 1800.")
    if not 0.0 <= overlap_seconds <= 2.0:
        raise ValueError("overlap_seconds must be between 0 and 2.")
    if silence_search_window_seconds < 0:
        raise ValueError("silence_search_window_seconds must be non-negative.")
    video_path, output_dir = Path(video_path), Path(output_dir)
    metadata = probe_audio_metadata(video_path)
    duration = float(metadata["source_duration_seconds"] or metadata["audio_duration_seconds"])
    source_hash = _sha256(video_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        manifest = {}
    silence_intervals = (
        _detect_silence_intervals(video_path, timeout_seconds=timeout_seconds)
        if silence_aware
        else []
    )
    boundaries = _plan_chunk_boundaries(
        duration,
        chunk_seconds,
        silence_intervals,
        search_window_seconds=silence_search_window_seconds,
    )
    compatible = (
        manifest.get("source_sha256") == source_hash
        and manifest.get("chunk_seconds") == chunk_seconds
        and manifest.get("overlap_seconds") == overlap_seconds
        and manifest.get("silence_aware") == silence_aware
        and manifest.get("boundaries") == boundaries
    )
    completed = dict(manifest.get("chunks") or {}) if compatible else {}
    chunks = []
    count = len(boundaries) - 1
    for index in range(count):
        core_start = boundaries[index]
        core_end = boundaries[index + 1]
        start = max(0.0, core_start - (overlap_seconds / 2 if index else 0.0))
        end = min(
            duration,
            core_end + (overlap_seconds / 2 if index < count - 1 else 0.0),
        )
        expected = end - start
        target = output_dir / f"audio_{index:05d}.wav"
        key = str(index)
        previous = completed.get(key) or {}
        valid = (
            target.is_file()
            and previous.get("sha256") == _sha256(target)
            and abs(float(previous.get("duration_seconds", 0)) - expected)
            <= max(duration_tolerance_seconds, expected * 0.002)
            and abs(float(previous.get("start_seconds", -1)) - start) < 0.001
        )
        if not valid:
            target.unlink(missing_ok=True)
            temporary = target.with_name(target.stem + ".partial.wav")
            temporary.unlink(missing_ok=True)
            _run(
                [
                    _binary("ffmpeg"),
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(video_path),
                    "-ss",
                    str(start),
                    "-t",
                    str(expected),
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-sn",
                    "-dn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    "-f",
                    "wav",
                    "-y",
                    str(temporary),
                ],
                timeout_seconds,
            )
            info = _wav_info(temporary)
            if (
                info["sample_rate_hz"] != 16000
                or info["channels"] != 1
                or info["sample_width_bytes"] != 2
            ):
                temporary.unlink(missing_ok=True)
                raise AudioProcessingError(f"Audio chunk {index} is not 16 kHz mono 16-bit PCM.")
            if abs(info["duration_seconds"] - expected) > max(
                duration_tolerance_seconds, expected * 0.002
            ):
                temporary.unlink(missing_ok=True)
                raise AudioProcessingError(f"Audio chunk {index} duration mismatch.")
            temporary.replace(target)
            previous = {
                "start_seconds": start,
                "end_seconds": end,
                "core_start_seconds": core_start,
                "core_end_seconds": core_end,
                "duration_seconds": info["duration_seconds"],
                "overlap_seconds": round(expected - (core_end - core_start), 6),
                "sha256": _sha256(target),
                "status": "completed",
            }
            completed[key] = previous
            _write_json_atomic(
                manifest_path,
                {
                    "source_sha256": source_hash,
                    "source_duration_seconds": duration,
                    "chunk_seconds": chunk_seconds,
                    "overlap_seconds": overlap_seconds,
                    "silence_aware": silence_aware,
                    "boundaries": boundaries,
                    "total_chunks": count,
                    "chunks": completed,
                },
            )
        chunks.append({"index": index, "path": str(target), **previous})
    covered_core = sum(
        float(item["core_end_seconds"]) - float(item["core_start_seconds"])
        for item in chunks
    )
    tolerance = max(duration_tolerance_seconds, duration * 0.0005)
    if abs(covered_core - duration) > tolerance:
        raise AudioProcessingError(
            "Audio chunk core ranges cover "
            f"{covered_core:.3f}s but source audio duration is {duration:.3f}s."
        )
    return {
        "status": "completed",
        "source_sha256": source_hash,
        "source_duration_seconds": duration,
        "total_chunks": count,
        "completed_chunks": len(chunks),
        "chunk_seconds": chunk_seconds,
        "overlap_seconds": overlap_seconds,
        "silence_aware": silence_aware,
        "silence_interval_count": len(silence_intervals),
        "boundaries": boundaries,
        "chunks": chunks,
        "manifest_path": str(manifest_path),
    }
