from argparse import ArgumentTypeError
from pathlib import Path
import time

import pytest

from scripts.benchmark_indicconformer import (
    _PeakMemorySampler,
    evaluate_reference,
    parse_thread_sweep,
)
from trading_intelligence.video.indicconformer import transcribe_hindi


@pytest.mark.parametrize("window_seconds", [4, 61])
def test_indicconformer_rejects_unsafe_window_sizes(tmp_path: Path, window_seconds: int) -> None:
    with pytest.raises(ValueError, match="window_seconds"):
        transcribe_hindi(tmp_path / "audio.wav", window_seconds=window_seconds)


@pytest.mark.parametrize("num_threads", [0, 5])
def test_indicconformer_bounds_cpu_threads(tmp_path: Path, num_threads: int) -> None:
    with pytest.raises(ValueError, match="num_threads"):
        transcribe_hindi(tmp_path / "audio.wav", num_threads=num_threads)


def test_indicconformer_requires_existing_audio_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        transcribe_hindi(tmp_path / "missing.wav")


@pytest.mark.parametrize(("value", "expected"), [("1,2,4", (1, 2, 4)), (" 2, 3 ", (2, 3))])
def test_parse_thread_sweep(value: str, expected: tuple[int, ...]) -> None:
    assert parse_thread_sweep(value) == expected


@pytest.mark.parametrize("value", ["0,2", "1,5", "1,1", "one,two", ""])
def test_parse_thread_sweep_rejects_invalid_values(value: str) -> None:
    with pytest.raises(ArgumentTypeError):
        parse_thread_sweep(value)


def test_reference_evaluation_uses_human_reference() -> None:
    metrics = evaluate_reference("gold buy now", "gold buy now")
    assert metrics["wer"] == 0
    assert metrics["cer"] == 0
    assert metrics["reference_type"] == "user_supplied_human_reviewed_transcript"



def test_peak_memory_sampler_records_process_and_system_memory() -> None:
    with _PeakMemorySampler(interval_seconds=0.01) as sampler:
        time.sleep(0.03)

    assert sampler.sample_count >= 2
    assert sampler.peak_rss_mb is not None
    assert sampler.peak_rss_mb > 0
    assert sampler.minimum_available_ram_mb is not None
    assert sampler.minimum_available_ram_mb > 0
