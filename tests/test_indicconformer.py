from pathlib import Path

import pytest

from trading_intelligence.video.indicconformer import transcribe_hindi


@pytest.mark.parametrize("window_seconds", [4, 31])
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
