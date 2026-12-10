"""Benchmark the optional offline AI4Bharat IndicConformer Hindi backend."""

from __future__ import annotations

import argparse
import json
import time
import wave
from pathlib import Path

from trading_intelligence.video.indicconformer import transcribe_hindi


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="16 kHz mono 16-bit PCM WAV")
    parser.add_argument("--window-seconds", type=int, default=15)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--transcript-output", type=Path)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    with wave.open(str(args.audio), "rb") as wav_file:
        duration = wav_file.getnframes() / wav_file.getframerate()
    started = time.perf_counter()
    result = transcribe_hindi(
        args.audio,
        cache_dir=args.cache_dir,
        window_seconds=args.window_seconds,
        num_threads=args.num_threads,
    )
    elapsed = time.perf_counter() - started
    result["audio_duration_seconds"] = round(duration, 3)
    result["elapsed_seconds"] = round(elapsed, 3)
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
