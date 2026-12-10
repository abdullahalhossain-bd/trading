"""Benchmark the optional offline AI4Bharat IndicConformer Hindi backend."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import wave
from pathlib import Path

from trading_intelligence.video.indicconformer import transcribe_hindi


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="16 kHz mono 16-bit PCM WAV")
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--duration-seconds", type=float)
    parser.add_argument("--window-seconds", type=int, default=15)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument(
        "--min-available-ram-mb",
        type=int,
        default=512,
        help="Minimum host-available RAM required before setup and each inference window.",
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--transcript-output", type=Path)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    if args.start_seconds < 0 or (args.duration_seconds is not None and args.duration_seconds <= 0):
        parser.error("start-seconds must be >= 0 and duration-seconds must be > 0.")
    if args.min_available_ram_mb < 256:
        parser.error("min-available-ram-mb must be at least 256.")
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
            source.setpos(start_frame)
            with wave.open(str(selected_audio), "wb") as target:
                target.setnchannels(1)
                target.setsampwidth(2)
                target.setframerate(16000)
                remaining = selected_frames
                while remaining:
                    frames = min(remaining, 16000 * 30)
                    block = source.readframes(frames)
                    if not block:
                        break
                    target.writeframesraw(block)
                    remaining -= len(block) // 2
            started = time.perf_counter()
            result = transcribe_hindi(
                selected_audio,
                cache_dir=args.cache_dir,
                window_seconds=args.window_seconds,
                num_threads=args.num_threads,
                min_available_ram_mb=args.min_available_ram_mb,
            )
    offset_ms = round(args.start_seconds * 1000)
    for segment in result["segments"]:
        segment["start_ms"] += offset_ms
        segment["end_ms"] += offset_ms
        segment["timestamp_basis"] = "source_audio_playback_time"
    elapsed = time.perf_counter() - started
    result["audio_start_seconds"] = round(args.start_seconds, 3)
    result["audio_duration_seconds"] = round(duration, 3)
    result["elapsed_seconds"] = round(elapsed, 3)
    result["real_time_factor"] = round(elapsed / duration, 4) if duration else None
    result["speed_multiplier"] = round(duration / elapsed, 2) if elapsed else None
    result["real_time_factor"] = round(elapsed / duration, 4) if duration else None
    result["speed_multiplier"] = round(duration / elapsed, 2) if elapsed else None

    if args.transcript_output:
        args.transcript_output.write_text(result["transcript_text"] + "\n", encoding="utf-8")
    if args.json_output:
        args.json_output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
