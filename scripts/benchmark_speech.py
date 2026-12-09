from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
import wave
from pathlib import Path


def extract_sample(source: Path, target: Path, start: float, duration: float) -> None:
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        str(start),
        "-i",
        str(source),
        "-t",
        str(duration),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-y",
        str(target),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark a short audio sample with the local faster-whisper CPU backend."
    )
    parser.add_argument("audio", type=Path, help="Source audio/video file readable by FFmpeg")
    parser.add_argument("--start-seconds", type=float, default=0)
    parser.add_argument("--duration-seconds", type=float, default=120)
    parser.add_argument("--model", choices=("tiny", "base"), default="base")
    parser.add_argument("--language", default="hi", help="Whisper language code or 'auto'")
    parser.add_argument("--beam-size", type=int, choices=(1, 3, 5), default=1)
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--transcript-output", type=Path, help="Optional path to save the full timestamped transcript")
    args = parser.parse_args()

    if not args.audio.is_file():
        parser.error(f"Audio/video file does not exist: {args.audio}")
    if args.start_seconds < 0 or args.duration_seconds <= 0:
        parser.error("Start must be >= 0 and duration must be > 0.")
    if not 1 <= args.cpu_threads <= 8:
        parser.error("--cpu-threads must be between 1 and 8.")

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise SystemExit('Install speech extras first: pip install -e ".[speech]"') from exc

    from trading_intelligence.video.speech import TRADING_TERMINOLOGY_PROMPT

    try:
        import psutil
    except ImportError:
        psutil = None

    with tempfile.TemporaryDirectory(prefix="tip_asr_benchmark_") as temp_dir:
        sample = Path(temp_dir) / "sample_16khz_mono.wav"
        extract_sample(args.audio.resolve(), sample, args.start_seconds, args.duration_seconds)

        with wave.open(str(sample), "rb") as wav_file:
            audio_seconds = wav_file.getnframes() / wav_file.getframerate()
        process = psutil.Process() if psutil else None
        rss_before_mb = process.memory_info().rss / (1024 * 1024) if process else None
        started = time.perf_counter()
        model = WhisperModel(
            args.model,
            device="cpu",
            compute_type="int8",
            cpu_threads=args.cpu_threads,
            num_workers=1,
        )
        segments_iter, info = model.transcribe(
            str(sample),
            language=None if args.language.lower() == "auto" else args.language,
            beam_size=args.beam_size,
            vad_filter=True,
            condition_on_previous_text=False,
            initial_prompt=TRADING_TERMINOLOGY_PROMPT,
            word_timestamps=False,
        )
        segments = list(segments_iter)
        elapsed = time.perf_counter() - started
        rss_after_mb = process.memory_info().rss / (1024 * 1024) if process else None

    transcript_text = "".join(
        f"[{args.start_seconds + segment.start:.2f}s - "
        f"{args.start_seconds + segment.end:.2f}s] {segment.text.strip()}\\n"
        for segment in segments
    )
    if args.transcript_output:
        args.transcript_output.parent.mkdir(parents=True, exist_ok=True)
        args.transcript_output.write_text(transcript_text, encoding="utf-8")

    result = {
        "backend": "faster-whisper",
        "model": args.model,
        "device": "cpu",
        "compute_type": "int8",
        "language_requested": args.language,
        "language_detected": info.language,
        "language_probability": round(info.language_probability, 4),
        "beam_size": args.beam_size,
        "cpu_threads": args.cpu_threads,
        "audio_seconds": audio_seconds,
        "elapsed_seconds": round(elapsed, 3),
        "real_time_factor": round(elapsed / audio_seconds, 3),
        "segment_count": len(segments),
        "rss_before_mb": round(rss_before_mb, 1) if rss_before_mb is not None else None,
        "rss_after_mb": round(rss_after_mb, 1) if rss_after_mb is not None else None,
        "sample_text_preview": " ".join(s.text.strip() for s in segments[:8])[:1000],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
