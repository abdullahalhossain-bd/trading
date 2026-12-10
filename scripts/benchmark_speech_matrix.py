from __future__ import annotations

import argparse
import itertools
import json
import platform
import tempfile
import threading
import time
import wave
from pathlib import Path

import psutil

from trading_intelligence.video.audio import extract_audio
from trading_intelligence.video.speech import transcribe_audio


class MemorySampler:
    """Sample process RSS and system-available RAM during one benchmark run."""

    def __init__(self, process, interval_seconds: float = 0.1):
        self.process = process
        self.interval_seconds = interval_seconds
        self.stop_event = threading.Event()
        self.peak_rss_bytes = 0
        self.minimum_available_bytes = psutil.virtual_memory().available
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample_once(self):
        try:
            self.peak_rss_bytes = max(
                self.peak_rss_bytes, self.process.memory_info().rss
            )
            self.minimum_available_bytes = min(
                self.minimum_available_bytes, psutil.virtual_memory().available
            )
        except psutil.Error:
            pass

    def _sample(self):
        while not self.stop_event.is_set():
            self._sample_once()
            self.stop_event.wait(self.interval_seconds)

    def __enter__(self):
        self._sample_once()
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.stop_event.set()
        self.thread.join(timeout=2)
        self._sample_once()


def parse_values(value: str, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sweep Faster-Whisper chunk/decoder settings on a real local recording."
    )
    parser.add_argument("video_or_audio", type=Path)
    parser.add_argument("--language", default="auto")
    parser.add_argument(
        "--model", default="base", choices=("tiny", "base", "small", "medium", "large-v3")
    )
    parser.add_argument("--chunk-seconds", default="300")
    parser.add_argument("--beam-sizes", default="1,3")
    parser.add_argument("--cpu-threads", default="6")
    parser.add_argument(
        "--parallel-workers",
        default="1",
        help="Default is the memory-safe single worker; opt into 2 only after a safe baseline.",
    )
    parser.add_argument("--vad", default="on,off", choices=None)
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not args.video_or_audio.is_file():
        parser.error(f"Input does not exist: {args.video_or_audio}")
    if args.reference is not None and not args.reference.is_file():
        parser.error(f"Reference transcript does not exist: {args.reference}")

    from trading_intelligence.video.speech import SUPPORTED_MODELS

    if args.model not in SUPPORTED_MODELS:
        parser.error(f"Unsupported model: {args.model}")
    chunk_sizes = parse_values(args.chunk_seconds, int)
    beam_sizes = parse_values(args.beam_sizes, int)
    cpu_threads = parse_values(args.cpu_threads, int)
    workers = parse_values(args.parallel_workers, int)
    vad_modes = [item.strip().lower() for item in args.vad.split(",") if item.strip()]
    if any(item not in {"on", "off"} for item in vad_modes):
        parser.error("--vad accepts comma-separated on/off values.")

    reference_text = args.reference.read_text(encoding="utf-8") if args.reference else None
    process = psutil.Process()
    results = []
    with tempfile.TemporaryDirectory(prefix="tip_asr_matrix_") as temp_dir:
        audio_path = Path(temp_dir) / "benchmark_16khz_mono.wav"
        extraction_started = time.perf_counter()
        extract_audio(args.video_or_audio, audio_path)
        audio_extraction_seconds = time.perf_counter() - extraction_started
        for chunk, beam, thread_count, worker_count, vad in itertools.product(
            chunk_sizes, beam_sizes, cpu_threads, workers, vad_modes
        ):
            rss_before = process.memory_info().rss
            cpu_before = process.cpu_times()
            started = time.perf_counter()
            with MemorySampler(process) as memory_sampler:
                result = transcribe_audio(
                    audio_path,
                    model_size=args.model,
                    language=None if args.language.lower() == "auto" else args.language,
                    device="cpu",
                    compute_type="int8",
                    chunk_seconds=chunk,
                    beam_size=beam,
                    cpu_threads=thread_count,
                    parallel_workers=worker_count,
                    vad_filter=vad == "on",
                )
            elapsed = time.perf_counter() - started
            rss_after = process.memory_info().rss
            cpu_after = process.cpu_times()
            with wave.open(str(audio_path), "rb") as wav:
                audio_seconds = wav.getnframes() / wav.getframerate()
            transcript = " ".join(segment["text"] for segment in result["segments"])
            row = {
                "model": args.model,
                "compute_type": "int8",
                "language_requested": args.language,
                "language_detected": result["language"],
                "chunk_seconds": chunk,
                "beam_size": beam,
                "cpu_threads": thread_count,
                "parallel_workers": worker_count,
                "vad": vad,
                "audio_seconds": round(audio_seconds, 3),
                "audio_extraction_seconds": round(audio_extraction_seconds, 3),
                "elapsed_seconds": round(elapsed, 3),
                "chunking_seconds": result.get("performance", {}).get("chunking_seconds"),
                "model_load_seconds": result.get("performance", {}).get("model_load_seconds"),
                "inference_seconds": result.get("performance", {}).get("inference_seconds"),
                "rtf": round(elapsed / audio_seconds, 4),
                "cpu_seconds": round(
                    (cpu_after.user + cpu_after.system) - (cpu_before.user + cpu_before.system), 3
                ),
                "rss_before_mb": round(rss_before / (1024 * 1024), 1),
                "rss_after_mb": round(rss_after / (1024 * 1024), 1),
                "peak_rss_mb": round(memory_sampler.peak_rss_bytes / (1024 * 1024), 1),
                "minimum_available_ram_mb": round(
                    memory_sampler.minimum_available_bytes / (1024 * 1024), 1
                ),
                "segment_count": len(result["segments"]),
                "language_fallback_count": result.get("language_fallback_count", 0),
                "transcript": transcript,
            }
            if reference_text is not None:
                from scripts.evaluate_transcript import error_rate

                row["wer"] = error_rate(reference_text, transcript)
                row["cer"] = error_rate(reference_text, transcript, characters=True)
            results.append(row)
            summary = {key: value for key, value in row.items() if key != "transcript"}
            print(json.dumps(summary, ensure_ascii=False))

    report = {
        "input": str(args.video_or_audio),
        "model": args.model,
        "hardware": {
            "platform": platform.platform(),
            "cpu_logical_count": psutil.cpu_count(logical=True),
            "total_ram_mb": round(psutil.virtual_memory().total / (1024 * 1024), 1),
        },
        "audio_extraction_seconds": round(audio_extraction_seconds, 3),
        "configurations_tested": len(results),
        "results": sorted(results, key=lambda item: item["rtf"]),
        "selection_note": (
            "Select by WER/CER first when a reference is supplied; otherwise this is a speed-only "
            "comparison and cannot establish transcription accuracy."
        ),
    }
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
