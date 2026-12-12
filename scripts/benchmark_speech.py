from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

MODEL_CHOICES = ("tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo")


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


def _segment_quality(segments: list[Any]) -> dict[str, Any]:
    """Summarize Whisper diagnostics without dropping potentially useful speech."""
    logprobs = [
        float(segment.avg_logprob)
        for segment in segments
        if getattr(segment, "avg_logprob", None) is not None
    ]
    no_speech = [
        float(segment.no_speech_prob)
        for segment in segments
        if getattr(segment, "no_speech_prob", None) is not None
    ]
    durations = [max(0.0, float(segment.end) - float(segment.start)) for segment in segments]
    low_confidence_count = 0
    for segment in segments:
        logprob = getattr(segment, "avg_logprob", None)
        no_speech_probability = getattr(segment, "no_speech_prob", None)
        if (logprob is not None and logprob < -1.0) or (
            no_speech_probability is not None and no_speech_probability > 0.5
        ):
            low_confidence_count += 1

    return {
        "avg_segment_logprob": round(sum(logprobs) / len(logprobs), 4) if logprobs else None,
        "avg_no_speech_probability": (
            round(sum(no_speech) / len(no_speech), 4) if no_speech else None
        ),
        "low_confidence_segment_count": low_confidence_count,
        "max_segment_duration_seconds": round(max(durations), 2) if durations else 0.0,
    }


def evaluate_reference(reference_text: str, hypothesis_text: str) -> dict[str, Any]:
    """Return human-reference WER/CER; model confidence is never used as accuracy."""
    from scripts.evaluate_transcript import error_rate

    return {
        "wer": error_rate(reference_text, hypothesis_text),
        "cer": error_rate(reference_text, hypothesis_text, characters=True),
        "reference_type": "user_supplied_human_reviewed_transcript",
    }


def _resolve_language_and_prompt(
    model: Any,
    sample_path: Path,
    requested_language: str,
    prompt_mode: str,
) -> tuple[str | None, str | None]:
    """Resolve auto language first, then use the production language-specific prompt."""
    from trading_intelligence.video.speech import _decode_audio, _initial_prompt

    requested = None if requested_language.lower() == "auto" else requested_language
    if requested is not None:
        language = requested
    else:
        audio = _decode_audio(sample_path)
        try:
            try:
                language, _, _ = model.detect_language(
                    audio=audio,
                    vad_filter=False,
                    language_detection_segments=1,
                    language_detection_threshold=0.0,
                )
            except TypeError:  # compatibility with older faster-whisper releases
                language, _, _ = model.detect_language(audio)
        finally:
            del audio
    return language, _initial_prompt(language, prompt_mode)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark local faster-whisper models; optionally score against a human reference."
        )
    )
    parser.add_argument("audio", type=Path, help="Source audio/video file readable by FFmpeg")
    parser.add_argument("--start-seconds", type=float, default=0)
    parser.add_argument("--duration-seconds", type=float, default=120)
    parser.add_argument("--model", choices=MODEL_CHOICES, default="tiny")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--compute-type",
        choices=("int8", "int8_float16", "float16", "float32"),
        default="int8",
    )
    parser.add_argument(
        "--min-available-ram-mb",
        type=int,
        default=512,
        help="Configured reserve; the model-specific safety floor may be higher.",
    )
    parser.add_argument("--language", default="hi", help="Whisper language code or 'auto'")
    parser.add_argument("--beam-size", type=int, choices=(1, 3, 5), default=1)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--parallel-workers", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument(
        "--prompt-mode",
        choices=("trading", "none"),
        default="trading",
        help="Compare trading terminology guidance against an unprompted baseline.",
    )
    parser.add_argument(
        "--vad-mode",
        choices=("on", "off"),
        default="on",
        help="Enable or disable voice activity detection.",
    )
    parser.add_argument(
        "--transcript-output",
        type=Path,
        help="Optional path to save the full timestamped transcript",
    )
    parser.add_argument(
        "--word-timestamps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable word-level alignment (default: enabled).",
    )
    parser.add_argument(
        "--reference-transcript",
        type=Path,
        help="Optional UTF-8 human-reviewed transcript for objective WER/CER scoring.",
    )
    args = parser.parse_args()

    if not args.audio.is_file():
        parser.error(f"Audio/video file does not exist: {args.audio}")
    if args.reference_transcript is not None and not args.reference_transcript.is_file():
        parser.error(f"Reference transcript does not exist: {args.reference_transcript}")
    if args.start_seconds < 0 or args.duration_seconds <= 0:
        parser.error("Start must be >= 0 and duration must be > 0.")
    if not 1 <= args.cpu_threads <= 8:
        parser.error("--cpu-threads must be between 1 and 8.")

    from trading_intelligence.video.speech_runtime import (
        InsufficientMemoryError,
        effective_model_ram_floor,
        ensure_available_ram,
    )

    ram_floor_mb = effective_model_ram_floor(args.model, args.min_available_ram_mb)
    try:
        ensure_available_ram(ram_floor_mb)
    except InsufficientMemoryError as exc:
        raise SystemExit(f"Benchmark not started: {exc}") from exc

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise SystemExit('Install speech extras first: pip install -e ".[speech]"') from exc

    try:
        import psutil
    except ImportError:
        psutil = None

    with tempfile.TemporaryDirectory(prefix="tip_asr_benchmark_") as temp_dir:
        sample = Path(temp_dir) / "sample_16khz_mono.wav"
        extract_sample(args.audio.resolve(), sample, args.start_seconds, args.duration_seconds)

        with wave.open(str(sample), "rb") as wav_file:
            audio_seconds = wav_file.getnframes() / wav_file.getframerate()
        try:
            ensure_available_ram(ram_floor_mb)
        except InsufficientMemoryError as exc:
            raise SystemExit(f"Benchmark not started after sample extraction: {exc}") from exc
        process = psutil.Process() if psutil else None
        rss_before_mb = process.memory_info().rss / (1024 * 1024) if process else None
        model_started = time.perf_counter()
        model = WhisperModel(
            args.model,
            device=args.device,
            compute_type=args.compute_type,
            cpu_threads=args.cpu_threads,
            num_workers=args.parallel_workers,
        )
        model_load_seconds = time.perf_counter() - model_started

        inference_started = time.perf_counter()
        try:
            ensure_available_ram(ram_floor_mb)
            resolved_language, initial_prompt = _resolve_language_and_prompt(
                model, sample, args.language, args.prompt_mode
            )
            ensure_available_ram(ram_floor_mb)
        except InsufficientMemoryError as exc:
            raise SystemExit(f"Benchmark paused before inference: {exc}") from exc

        segments_iter, info = model.transcribe(
            str(sample),
            language=resolved_language,
            beam_size=args.beam_size,
            vad_filter=args.vad_mode == "on",
            condition_on_previous_text=False,
            initial_prompt=initial_prompt,
            word_timestamps=args.word_timestamps,
        )
        segments = list(segments_iter)
        inference_seconds = time.perf_counter() - inference_started
        elapsed = model_load_seconds + inference_seconds
        rss_after_mb = process.memory_info().rss / (1024 * 1024) if process else None

    plain_transcript = " ".join(segment.text.strip() for segment in segments)
    timestamped_transcript = "".join(
        f"[{args.start_seconds + segment.start:.2f}s - "
        f"{args.start_seconds + segment.end:.2f}s] {segment.text.strip()}\n"
        for segment in segments
    )
    if args.transcript_output:
        args.transcript_output.parent.mkdir(parents=True, exist_ok=True)
        args.transcript_output.write_text(timestamped_transcript, encoding="utf-8")

    reference_metrics = None
    if args.reference_transcript is not None:
        reference_text = args.reference_transcript.read_text(encoding="utf-8-sig")
        reference_metrics = evaluate_reference(reference_text, plain_transcript)

    transcript_preview = plain_transcript[:1000]
    result = {
        "backend": "faster-whisper",
        "model": args.model,
        "device": args.device,
        "compute_type": args.compute_type,
        "language_requested": args.language,
        "language_detected": info.language,
        "language_probability": round(info.language_probability, 4),
        "prompt_mode": args.prompt_mode,
        "vad_mode": args.vad_mode,
        "word_timestamps": args.word_timestamps,
        "word_timestamp_count": sum(
            len(getattr(segment, "words", None) or []) for segment in segments
        ),
        "beam_size": args.beam_size,
        "cpu_threads": args.cpu_threads,
        "parallel_workers": args.parallel_workers,
        "ram_admission_floor_mb": ram_floor_mb,
        "audio_seconds": round(audio_seconds, 3),
        "elapsed_seconds": round(elapsed, 3),
        "model_load_seconds": round(model_load_seconds, 3),
        "inference_seconds": round(inference_seconds, 3),
        "real_time_factor": round(elapsed / audio_seconds, 3),
        "segment_count": len(segments),
        "transcript_char_count": len(plain_transcript),
        **_segment_quality(segments),
        "reference_evaluation": reference_metrics,
        "rss_before_mb": round(rss_before_mb, 1) if rss_before_mb is not None else None,
        "rss_after_mb": round(rss_after_mb, 1) if rss_after_mb is not None else None,
        "sample_text_preview": transcript_preview,
        "transcript_output": str(args.transcript_output) if args.transcript_output else None,
        "reference_transcript": (
            str(args.reference_transcript) if args.reference_transcript else None
        ),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
