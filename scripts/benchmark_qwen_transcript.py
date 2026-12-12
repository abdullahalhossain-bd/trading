from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from trading_intelligence.video.qwen_transcript_intelligence import (
    TranscriptInterpretationUnavailable,
    interpret_transcript_with_ollama,
)


def load_segments(path: Path) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict) or not isinstance(document.get("segments"), list):
        raise ValueError("Transcript JSON must contain a top-level 'segments' array.")
    return document["segments"]


def _valid_segment_text(segment: Any) -> str | None:
    if not isinstance(segment, dict):
        return None
    text = segment.get("text") or segment.get("original_text")
    start_ms, end_ms = segment.get("start_ms"), segment.get("end_ms")
    if (
        not isinstance(text, str)
        or not text.strip()
        or type(start_ms) is not int
        or type(end_ms) is not int
        or start_ms < 0
        or end_ms < start_ms
    ):
        return None
    return text.strip()


def _coverage_characters(
    segments: list[dict[str, Any]], covered_indices: set[int]
) -> tuple[int, int]:
    valid_characters = 0
    covered_characters = 0
    used_indices: set[int] = set()
    for position, segment in enumerate(segments):
        text = _valid_segment_text(segment)
        if text is None:
            continue
        raw_index = segment.get("segment_index", position)
        segment_index = raw_index if type(raw_index) is int and raw_index >= 0 else position
        if segment_index in used_indices:
            segment_index = position
        if segment_index in used_indices:
            continue
        used_indices.add(segment_index)
        valid_characters += len(text)
        if segment_index in covered_indices:
            covered_characters += len(text)
    return covered_characters, valid_characters


def _peak_rss_monitor() -> tuple[list[int], threading.Event | None, threading.Thread | None]:
    try:
        import psutil

        process = psutil.Process()
        peak_rss = [process.memory_info().rss]
        stop_monitor = threading.Event()

        def monitor_memory() -> None:
            while not stop_monitor.wait(0.1):
                try:
                    peak_rss[0] = max(peak_rss[0], process.memory_info().rss)
                except (OSError, psutil.Error):
                    return

        monitor = threading.Thread(target=monitor_memory, daemon=True)
        monitor.start()
        return peak_rss, stop_monitor, monitor
    except ImportError:
        return [0], None, None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the production full-transcript Qwen interpreter, including "
            "all bounded chunks, coverage, latency and local process memory."
        )
    )
    parser.add_argument("transcript", type=Path, help="Path to transcript.json")
    parser.add_argument(
        "--base-url", default=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    )
    parser.add_argument("--model", default=os.getenv("OLLAMA_TEXT_MODEL", "qwen3:14b"))
    parser.add_argument("--timeout", type=float, default=180, help="Timeout per model chunk.")
    parser.add_argument("--max-segments", type=int, default=80, help="Maximum excerpts per chunk.")
    parser.add_argument("--chunk-segments", type=int, default=40)
    parser.add_argument("--max-characters", type=int, default=12_000, help="Characters per chunk.")
    parser.add_argument("--num-predict", type=int, default=4096)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Atomic chunk checkpoint for crash recovery/resume.",
    )
    parser.add_argument("--output", type=Path, help="Optional path to save the full JSON report.")
    args = parser.parse_args()

    if not args.transcript.is_file():
        parser.error(f"Transcript does not exist: {args.transcript}")
    if not 1 <= args.timeout <= 600:
        parser.error("--timeout must be between 1 and 600 seconds per chunk.")
    if not 1 <= args.max_segments <= 200 or not 100 <= args.max_characters <= 50_000:
        parser.error("Use 1..200 excerpts and 100..50000 characters per chunk.")
    if not 1 <= args.chunk_segments <= 80:
        parser.error("--chunk-segments must be between 1 and 80.")
    if not 256 <= args.num_predict <= 8192:
        parser.error("--num-predict must be between 256 and 8192.")
    if not 0 <= args.max_retries <= 2:
        parser.error("--max-retries must be between 0 and 2.")

    segments = load_segments(args.transcript)
    peak_rss, stop_monitor, monitor = _peak_rss_monitor()
    started = time.perf_counter()
    try:
        interpretation = interpret_transcript_with_ollama(
            segments,
            base_url=args.base_url,
            model=args.model,
            timeout_seconds=args.timeout,
            max_segments=args.max_segments,
            max_characters=args.max_characters,
            chunk_segments=args.chunk_segments,
            num_predict=args.num_predict,
            max_retries=args.max_retries,
            checkpoint_path=args.checkpoint,
        )
    except (
        TranscriptInterpretationUnavailable,
        OSError,
        ValueError,
        TypeError,
    ) as exc:
        raise SystemExit(f"Production Qwen transcript analysis failed: {exc}") from exc
    finally:
        if stop_monitor is not None:
            stop_monitor.set()
        if monitor is not None:
            monitor.join(timeout=1)

    total_seconds = time.perf_counter() - started
    chunks = interpretation.get("chunk_results", [])
    completed_chunks = [item for item in chunks if item.get("status") == "completed"]
    total_eval_count = sum(
        item.get("ollama_eval_count") or 0
        for item in completed_chunks
        if isinstance(item.get("ollama_eval_count"), (int, float))
    )
    total_eval_duration_ns = sum(
        item.get("ollama_eval_duration_ns") or 0
        for item in completed_chunks
        if isinstance(item.get("ollama_eval_duration_ns"), (int, float))
    )
    tokens_per_second = (
        round(total_eval_count / (total_eval_duration_ns / 1_000_000_000), 2)
        if total_eval_duration_ns > 0
        else None
    )
    covered_indices = set(interpretation.get("covered_segment_indices", []))
    covered_characters, valid_characters = _coverage_characters(segments, covered_indices)
    valid_segment_count = interpretation.get("valid_segment_count", 0)
    covered_segment_count = interpretation.get("covered_segment_count", 0)
    result = {
        "backend": "production_ollama_full_transcript",
        "model": args.model,
        "transcript": str(args.transcript),
        "input_segment_count": interpretation.get("input_segment_count", len(segments)),
        "valid_segment_count": valid_segment_count,
        "covered_segment_count": covered_segment_count,
        "segment_coverage_percent": round(
            100 * covered_segment_count / max(1, valid_segment_count), 2
        ),
        "character_coverage_percent": round(100 * covered_characters / max(1, valid_characters), 2),
        "coverage_status": interpretation.get("coverage_status", "unavailable"),
        "failed_segment_indices": interpretation.get("failed_segment_indices", []),
        "excluded_input_positions": interpretation.get("excluded_input_positions", []),
        "ordering_violation_count": interpretation.get("ordering_violation_count", 0),
        "overlap_count": interpretation.get("overlap_count", 0),
        "anomaly_segment_indices": interpretation.get("anomaly_segment_indices", []),
        "timestamp_anomalies": interpretation.get("timestamp_anomalies", []),
        "timestamp_diagnostic_scope": interpretation.get("timestamp_diagnostic_scope"),
        "sampling_strategy": interpretation.get("sampling_strategy"),
        "chunk_count": interpretation.get("chunk_count", len(chunks)),
        "completed_chunk_count": interpretation.get("completed_chunk_count", 0),
        "failed_chunk_count": interpretation.get("failed_chunk_count", 0),
        "chunk_results": chunks,
        "hypothesis_count": interpretation.get("hypothesis_count", 0),
        "qualified_hypothesis_count": interpretation.get("qualified_hypothesis_count", 0),
        "hypothesis_quality_counts": interpretation.get("hypothesis_quality_counts", {}),
        "analysis_status": interpretation.get("analysis_status"),
        "resumed_chunk_count": interpretation.get("resumed_chunk_count", 0),
        "checkpoint_path": interpretation.get("checkpoint_path"),
        "invalid_evidence_quote_count": interpretation.get("invalid_evidence_quote_count", 0),
        "total_seconds": round(total_seconds, 3),
        "mean_chunk_seconds": (
            round(
                sum(item.get("duration_seconds", 0) for item in chunks) / len(chunks),
                3,
            )
            if chunks
            else None
        ),
        "first_chunk_seconds": (chunks[0].get("duration_seconds") if chunks else None),
        "ollama_eval_count": total_eval_count,
        "tokens_per_second": tokens_per_second,
        "peak_local_process_rss_mb": (
            round(peak_rss[0] / (1024 * 1024), 1) if monitor is not None else None
        ),
        "remote_colab_ram_vram_included": False,
        "source_transcript_modified": interpretation.get("source_transcript_modified"),
        "interpretation_status": interpretation.get("interpretation_status"),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        result["report_path"] = str(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
