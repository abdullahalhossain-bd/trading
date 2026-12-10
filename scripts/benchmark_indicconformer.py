"""Benchmark IndicConformer CPU settings and optionally score against a human reference."""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

from trading_intelligence.video.indicconformer import transcribe_hindi


def parse_num_threads(value: str) -> int | None:
    """Parse a fixed CPU thread count or the RAM-aware auto mode."""
    if value.strip().lower() == "auto":
        return None
    try:
        threads = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "num-threads must be an integer from 1 to 4 or auto"
        ) from exc
    if not 1 <= threads <= 4:
        raise argparse.ArgumentTypeError("num-threads must be between 1 and 4 or auto")
    return threads


def parse_thread_sweep(value: str) -> tuple[int, ...]:
    """Parse unique CPU thread counts in the supported range."""
    try:
        values = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("thread sweep must be comma-separated integers") from exc
    if not values or any(item < 1 or item > 4 for item in values):
        raise argparse.ArgumentTypeError("thread counts must be between 1 and 4")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("thread counts must be unique")
    return values


def evaluate_reference(reference_text: str, hypothesis_text: str) -> dict[str, Any]:
    """Score against an explicitly supplied human-reviewed transcript."""
    from trading_intelligence.video.transcript_validation import evaluate_transcript

    return {
        **evaluate_transcript(reference_text, hypothesis_text),
        "reference_type": "user_supplied_human_reviewed_transcript",
    }


def _memory_snapshot() -> tuple[int | None, float | None]:
    try:
        import psutil
    except ImportError:
        return None, None
    return (
        int(psutil.virtual_memory().available // (1024 * 1024)),
        round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
    )


class _PeakMemorySampler:
    """Sample process RSS and system-available RAM while an inference run executes."""

    def __init__(self, interval_seconds: float = 0.05) -> None:
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_rss_mb: float | None = None
        self.minimum_available_ram_mb: int | None = None
        self.sample_count = 0
        try:
            import psutil
        except ImportError:
            self._psutil = None
            self._process = None
        else:
            self._psutil = psutil
            self._process = psutil.Process()

    def _sample(self) -> None:
        if self._psutil is None or self._process is None:
            return
        try:
            rss_mb = self._process.memory_info().rss / (1024 * 1024)
            available_mb = int(self._psutil.virtual_memory().available // (1024 * 1024))
        except (self._psutil.Error, OSError):
            return
        self.peak_rss_mb = max(self.peak_rss_mb or 0.0, rss_mb)
        self.minimum_available_ram_mb = (
            available_mb
            if self.minimum_available_ram_mb is None
            else min(self.minimum_available_ram_mb, available_mb)
        )
        self.sample_count += 1

    def _sample_until_stopped(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def __enter__(self) -> _PeakMemorySampler:
        self._sample()
        if self._psutil is not None:
            self._thread = threading.Thread(
                target=self._sample_until_stopped,
                name="indicconformer-memory-sampler",
                daemon=True,
            )
            self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()


def _extract_sample(
    source: wave.Wave_read, target: Path, start_frame: int, selected_frames: int
) -> None:
    source.setpos(start_frame)
    with wave.open(str(target), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        remaining = selected_frames
        while remaining:
            block = source.readframes(min(remaining, 16000 * 30))
            if not block:
                break
            output.writeframesraw(block)
            remaining -= len(block) // 2


def _run_one(
    audio: Path,
    *,
    duration: float,
    start_seconds: float,
    window_seconds: int,
    num_threads: int | None,
    cache_dir: Path | None,
    reference_text: str | None,
    transcript_output: Path | None,
) -> dict[str, Any]:
    available_before, rss_before = _memory_snapshot()
    with _PeakMemorySampler() as memory_sampler:
        started = time.perf_counter()
        result = transcribe_hindi(
            audio, cache_dir=cache_dir, window_seconds=window_seconds, num_threads=num_threads
        )
        elapsed = time.perf_counter() - started
    available_after, rss_after = _memory_snapshot()

    offset_ms = round(start_seconds * 1000)
    for segment in result["segments"]:
        segment["start_ms"] += offset_ms
        segment["end_ms"] += offset_ms
        segment["timestamp_basis"] = "source_audio_playback_time"

    result.update(
        {
            "audio_start_seconds": round(start_seconds, 3),
            "audio_duration_seconds": round(duration, 3),
            "elapsed_seconds": round(elapsed, 3),
            "real_time_factor": round(elapsed / duration, 4) if duration else None,
            "speed_multiplier": round(duration / elapsed, 2) if elapsed else None,
            "num_threads": result.get("num_threads", num_threads),
            "thread_selection": "auto" if num_threads is None else "fixed",
            "available_ram_before_mb": available_before,
            "available_ram_after_mb": available_after,
            "rss_before_mb": rss_before,
            "rss_after_mb": rss_after,
            "peak_rss_mb": (
                round(memory_sampler.peak_rss_mb, 1)
                if memory_sampler.peak_rss_mb is not None
                else None
            ),
            "minimum_available_ram_mb": memory_sampler.minimum_available_ram_mb,
            "memory_sample_interval_ms": 50,
            "memory_sample_count": memory_sampler.sample_count,
            "peak_rss_measured": memory_sampler.sample_count > 0,
            "reference_evaluation": (
                evaluate_reference(reference_text, result["transcript_text"])
                if reference_text is not None
                else None
            ),
        }
    )
    if transcript_output is not None:
        transcript_output.parent.mkdir(parents=True, exist_ok=True)
        transcript_output.write_text(result["transcript_text"] + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="16 kHz mono 16-bit PCM WAV")
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--duration-seconds", type=float)
    parser.add_argument("--window-seconds", type=int, default=30)
    parser.add_argument("--num-threads", type=parse_num_threads, default=2)
    parser.add_argument(
        "--thread-sweep",
        type=parse_thread_sweep,
        help="Sequential CPU comparison, e.g. 1,2,3,4; overrides --num-threads.",
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--transcript-output", type=Path)
    parser.add_argument("--reference-transcript", type=Path)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    if args.start_seconds < 0 or (args.duration_seconds is not None and args.duration_seconds <= 0):
        parser.error("start-seconds must be >= 0 and duration-seconds must be > 0.")
    if args.reference_transcript is not None and not args.reference_transcript.is_file():
        parser.error(f"Reference transcript does not exist: {args.reference_transcript}")

    reference_text = (
        args.reference_transcript.read_text(encoding="utf-8-sig")
        if args.reference_transcript is not None
        else None
    )
    thread_counts = args.thread_sweep or (args.num_threads,)

    with wave.open(str(args.audio), "rb") as source:
        if (
            source.getnchannels() != 1
            or source.getsampwidth() != 2
            or source.getframerate() != 16000
        ):
            parser.error("Input must be 16 kHz mono 16-bit PCM WAV.")
        total_frames = source.getnframes()
        start_frame = round(args.start_seconds * 16000)
        if start_frame >= total_frames:
            parser.error("start-seconds is beyond the end of the audio.")
        requested_frames = (
            round(args.duration_seconds * 16000)
            if args.duration_seconds is not None
            else total_frames - start_frame
        )
        selected_frames = min(requested_frames, total_frames - start_frame)
        duration = selected_frames / 16000

        with tempfile.TemporaryDirectory(prefix="indicconformer_benchmark_") as tmp:
            selected_audio = Path(tmp) / "benchmark.wav"
            _extract_sample(source, selected_audio, start_frame, selected_frames)
            runs = []
            for threads in thread_counts:
                transcript_path = None
                if args.transcript_output is not None:
                    transcript_path = (
                        args.transcript_output
                        if len(thread_counts) == 1
                        else args.transcript_output.with_name(
                            f"{args.transcript_output.stem}.threads-{threads}"
                            f"{args.transcript_output.suffix}"
                        )
                    )
                runs.append(
                    _run_one(
                        selected_audio,
                        duration=duration,
                        start_seconds=args.start_seconds,
                        window_seconds=args.window_seconds,
                        num_threads=threads,
                        cache_dir=args.cache_dir,
                        reference_text=reference_text,
                        transcript_output=transcript_path,
                    )
                )

    if len(runs) == 1:
        output: dict[str, Any] = runs[0]
    else:
        fastest = min(runs, key=lambda item: item["real_time_factor"])
        output = {
            "benchmark_type": "sequential_cpu_thread_sweep",
            "selection_rule": "lowest_real_time_factor_only",
            "accuracy_must_be_reviewed_separately": True,
            "fastest_run_num_threads": fastest["num_threads"],
            "runs": runs,
        }

    rendered = json.dumps(output, ensure_ascii=False, indent=2)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
