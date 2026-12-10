from pathlib import Path

import pytest

from trading_intelligence.video.indicconformer import summarize_windows, transcribe_hindi


@pytest.mark.parametrize("window_seconds", [4, 31])
def test_indicconformer_rejects_unsafe_window_sizes(tmp_path: Path, window_seconds: int) -> None:
    with pytest.raises(ValueError, match="window_seconds"):
        transcribe_hindi(tmp_path / "audio.wav", window_seconds=window_seconds)


@pytest.mark.parametrize("num_threads", [0, 5])
def test_indicconformer_bounds_cpu_threads(tmp_path: Path, num_threads: int) -> None:
    with pytest.raises(ValueError, match="num_threads"):
        transcribe_hindi(tmp_path / "audio.wav", num_threads=num_threads)


def test_indicconformer_rejects_low_ram_reserve(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="min_available_ram_mb"):
        transcribe_hindi(tmp_path / "audio.wav", min_available_ram_mb=255)


def test_indicconformer_requires_existing_audio_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        transcribe_hindi(tmp_path / "missing.wav")


def test_indicconformer_summarizes_empty_windows_and_text_lengths() -> None:
    summary = summarize_windows(
        [{"text": "हिंदी"}, {"text": "trading"}],
        total_windows=4,
    )

    assert summary == {
        "total_windows": 4,
        "emitted_windows": 2,
        "empty_windows": 2,
        "empty_window_ratio": 0.5,
        "transcript_char_count": 12,
        "min_segment_char_count": 5,
        "max_segment_char_count": 7,
        "mean_segment_char_count": 6.0,
    }


def test_indicconformer_empty_audio_summary_is_safe() -> None:
    summary = summarize_windows([], total_windows=0)

    assert summary["empty_window_ratio"] == 0.0
    assert summary["mean_segment_char_count"] == 0.0
