from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

from trading_intelligence.video.dual_engine import run_hindi_candidate_pass
from trading_intelligence.video.speech import transcribe_audio


def extract_sample(source: Path, target: Path, start: float, duration: float) -> None:
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", str(start), "-i", str(source), "-t", str(duration),
        "-map", "0:a:0", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", "-y", str(target),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)


class ResourceSampler:
    """Sample process RSS and system available RAM while either ASR engine runs."""

    def __init__(self, interval_seconds: float = 0.1) -> None:
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process: Any = None
        self.peak_rss_mb: float | None = None
        self.minimum_available_ram_mb: float | None = None
        self.samples = 0

    def __enter__(self) -> ResourceSampler:
        try:
            import psutil
        except ImportError:
            return self
        self._process = psutil.Process()
        self._stop.clear()

        def sample() -> None:
            while not self._stop.is_set():
                try:
                    rss = self._process.memory_info().rss / (1024 * 1024)
                    available = psutil.virtual_memory().available / (1024 * 1024)
                    self.peak_rss_mb = max(self.peak_rss_mb or 0.0, rss)
                    self.minimum_available_ram_mb = (
                        available
                        if self.minimum_available_ram_mb is None
                        else min(self.minimum_available_ram_mb, available)
                    )
                    self.samples += 1
                except (psutil.Error, OSError):
                    pass
                self._stop.wait(self.interval_seconds)

        self._thread = threading.Thread(
            target=sample, name="asr-resource-sampler", daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)


def _reference_metrics(reference_path: Path | None, hypothesis: str) -> dict[str, Any] | None:
    if reference_path is None:
        return None
    from scripts.evaluate_transcript import error_rate

    reference = reference_path.read_text(encoding="utf-8-sig")
    return {
        "wer": error_rate(reference, hypothesis),
        "cer": error_rate(reference, hypothesis, characters=True),
        "reference_type": "user_supplied_human_reviewed_transcript",
    }


def _write_transcript(
    path: Path | None, segments: list[dict[str, Any]], offset_seconds: float
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for segment in segments:
        start = offset_seconds + float(segment.get("start_ms", 0)) / 1000
        end = offset_seconds + float(segment.get("end_ms", 0)) / 1000
        text = str(segment.get("text") or "").strip()
        if text:
            lines.append(f"[{start:.2f}s - {end:.2f}s] {text}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the production Faster-Whisper pipeline with the optional "
            "sequential IndicConformer Hindi pass."
        )
    )
    parser.add_argument("audio", type=Path, help="Source audio/video file readable by FFmpeg")
    parser.add_argument("--start-seconds", type=float, default=0)
    parser.add_argument("--duration-seconds", type=float, default=600)
    parser.add_argument(
        "--model",
        choices=("tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo"),
        default="tiny",
    )
    parser.add_argument("--indic", choices=("on", "off"), default="on")
    parser.add_argument(
        "--indic-window-seconds", type=int, choices=range(5, 61), default=30
    )
    parser.add_argument("--language", default=None, help="Optional forced Whisper language code")
    parser.add_argument("--language-hints", default="bn,hi,ur,en")
    parser.add_argument("--chunk-seconds", type=int, default=300)
    parser.add_argument("--beam-size", type=int, choices=(1, 3, 5), default=1)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument(
        "--parallel-workers", type=int, choices=(1, 2, 3, 4), default=1
    )
    parser.add_argument("--min-available-ram-mb", type=int, default=512)
    parser.add_argument("--language-window-seconds", type=int, default=0)
    parser.add_argument("--reference-transcript", type=Path)
    parser.add_argument("--indic-reference-transcript", type=Path)
    parser.add_argument("--whisper-output", type=Path)
    parser.add_argument("--indic-output", type=Path)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    if not args.audio.is_file():
        parser.error(f"Audio/video file does not exist: {args.audio}")
    if args.start_seconds < 0 or args.duration_seconds <= 0:
        parser.error("Start must be >= 0 and duration must be > 0.")
    if args.chunk_seconds < 30 or args.chunk_seconds > 900:
        parser.error("--chunk-seconds must be between 30 and 900.")
    if not 1 <= args.cpu_threads <= 8:
        parser.error("--cpu-threads must be between 1 and 8.")
    for reference in (args.reference_transcript, args.indic_reference_transcript):
        if reference is not None and not reference.is_file():
            parser.error(f"Reference transcript does not exist: {reference}")

    try:
        import psutil
    except ImportError as exc:
        raise SystemExit('Install dev extras for RAM sampling: pip install -e ".[dev]"') from exc

    hints = tuple(item.strip() for item in args.language_hints.split(",") if item.strip())
    with tempfile.TemporaryDirectory(prefix="tip_dual_asr_benchmark_") as temp_dir:
        sample = Path(temp_dir) / "sample_16khz_mono.wav"
        extraction_started = time.perf_counter()
        extract_sample(args.audio.resolve(), sample, args.start_seconds, args.duration_seconds)
        extraction_seconds = time.perf_counter() - extraction_started
        with wave.open(str(sample), "rb") as wav_file:
            audio_seconds = wav_file.getnframes() / wav_file.getframerate()
        available_before_mb = psutil.virtual_memory().available / (1024 * 1024)
        process = psutil.Process()
        rss_before_mb = process.memory_info().rss / (1024 * 1024)

        with ResourceSampler() as resources:
            whisper_started = time.perf_counter()
            whisper = transcribe_audio(
                sample,
                model_size=args.model,
                language=args.language,
                device="cpu",
                compute_type="int8",
                chunk_seconds=args.chunk_seconds,
                checkpoint_dir=Path(temp_dir) / "whisper_checkpoints",
                beam_size=args.beam_size,
                cpu_threads=args.cpu_threads,
                parallel_workers=args.parallel_workers,
                vad_filter=True,
                prompt_mode="trading",
                min_available_ram_mb=args.min_available_ram_mb,
                language_hints=hints,
                language_window_seconds=args.language_window_seconds,
            )
            whisper_elapsed = time.perf_counter() - whisper_started

            indic = run_hindi_candidate_pass(
                sample,
                whisper.get("segments") or [],
                enabled=args.indic == "on",
                window_seconds=args.indic_window_seconds,
            )
            total_elapsed = whisper_elapsed + float(indic.get("elapsed_seconds") or 0.0)

        whisper_segments = whisper.get("segments") or []
        indic_segments = indic.get("segments") or []
        whisper_text = " ".join(
            str(item.get("text") or "").strip() for item in whisper_segments
        )
        indic_text = str(indic.get("transcript_text") or "")
        _write_transcript(args.whisper_output, whisper_segments, args.start_seconds)
        _write_transcript(args.indic_output, indic_segments, args.start_seconds)

        result = {
            "benchmark": "production_sequential_dual_engine",
            "mode": "dual_engine" if args.indic == "on" else "whisper_only",
            "model": args.model,
            "audio_seconds": round(audio_seconds, 3),
            "source_start_seconds": args.start_seconds,
            "sample_extraction_seconds": round(extraction_seconds, 3),
            "whisper": {
                "elapsed_seconds": round(whisper_elapsed, 3),
                "segment_count": len(whisper_segments),
                "language_detected": whisper.get("language"),
                "languages_detected": whisper.get("languages_detected", []),
                "transcript_char_count": len(whisper_text),
                "reference_evaluation": _reference_metrics(
                    args.reference_transcript, whisper_text
                ),
                "transcript_output": (
                    str(args.whisper_output) if args.whisper_output else None
                ),
                "performance": whisper.get("performance", {}),
            },
            "indicconformer": {
                "status": indic.get("status"),
                "elapsed_seconds": indic.get("elapsed_seconds", 0.0),
                "engine": indic.get("engine"),
                "selected_windows": indic.get("selected_windows"),
                "total_windows": indic.get("total_windows"),
                "candidate_region_count": len(indic.get("candidate_regions", [])),
                "segment_count": len(indic_segments),
                "transcript_char_count": len(indic_text),
                "reference_evaluation": _reference_metrics(
                    args.indic_reference_transcript, indic_text
                ),
                "transcript_output": (
                    str(args.indic_output) if args.indic_output else None
                ),
                "timestamp_precision": indic.get("timestamp_precision"),
            },
            "total_elapsed_seconds": round(total_elapsed, 3),
            "end_to_end_elapsed_seconds": round(extraction_seconds + total_elapsed, 3),
            "real_time_factor": (
                round(total_elapsed / audio_seconds, 4) if audio_seconds else None
            ),
            "speed_multiplier": (
                round(audio_seconds / total_elapsed, 3) if total_elapsed else None
            ),
            "end_to_end_real_time_factor": (
                round((extraction_seconds + total_elapsed) / audio_seconds, 4)
                if audio_seconds
                else None
            ),
            "available_ram_before_mb": round(available_before_mb, 1),
            "minimum_available_ram_mb": (
                round(resources.minimum_available_ram_mb, 1)
                if resources.minimum_available_ram_mb is not None else None
            ),
            "rss_before_mb": round(rss_before_mb, 1),
            "peak_rss_mb": (
                round(resources.peak_rss_mb, 1)
                if resources.peak_rss_mb is not None
                else None
            ),
            "resource_sample_count": resources.samples,
            "resource_sample_interval_ms": 100,
            "asr_warnings": whisper.get("asr_warnings", []),
            "note": (
                "Run whisper-only and dual-engine modes in separate fresh processes. "
                "WER/CER is meaningful only against a human-reviewed reference in the "
                "same language and coverage as the hypothesis."
            ),
        }
        rendered = json.dumps(result, ensure_ascii=False, indent=2)
        print(rendered)
        if args.json_output:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
