from pathlib import Path

from trading_intelligence.video.dual_engine import (
    hindi_candidate_regions,
    run_hindi_candidate_pass,
)


def test_hindi_candidate_regions_uses_language_and_script() -> None:
    segments = [
        {"start_ms": 0, "end_ms": 1000, "language": "en", "text": "hello there"},
        {"start_ms": 1000, "end_ms": 2000, "language": "hi", "text": "namaste"},
        {"start_ms": 2500, "end_ms": 3500, "language": "en", "text": "यह ठीक है"},
        {"start_ms": -1, "end_ms": 100, "language": "hi", "text": "invalid"},
    ]

    assert hindi_candidate_regions(segments) == [(1000, 2000), (2500, 3500)]


def test_dual_engine_skips_indic_when_no_hindi_is_detected(tmp_path: Path) -> None:
    result = run_hindi_candidate_pass(
        tmp_path / "audio.wav",
        [{"start_ms": 0, "end_ms": 1000, "language": "en", "text": "hello"}],
        enabled=True,
        transcriber=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("not called")),
    )

    assert result["status"] == "skipped_no_hindi_regions"
    assert result["segments"] == []


def test_dual_engine_disabled_does_not_load_optional_model(tmp_path: Path) -> None:
    result = run_hindi_candidate_pass(
        tmp_path / "audio.wav",
        [{"start_ms": 0, "end_ms": 1000, "language": "hi", "text": "नमस्ते"}],
        enabled=False,
        transcriber=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("not called")),
    )

    assert result["status"] == "disabled"


def test_dual_engine_passes_only_detected_hindi_regions(tmp_path: Path) -> None:
    captured = {}

    def fake_transcriber(path, **kwargs):
        captured["path"] = path
        captured.update(kwargs)
        return {
            "engine": "indic-test",
            "window_seconds": 30,
            "num_threads": 2,
            "selected_windows": 1,
            "total_windows": 10,
            "confidence_available": False,
            "timestamp_precision": "window-level",
            "segments": [{"start_ms": 0, "end_ms": 30000, "text": "नमस्ते"}],
            "transcript_text": "नमस्ते",
        }

    result = run_hindi_candidate_pass(
        tmp_path / "audio.wav",
        [
            {"start_ms": 1000, "end_ms": 5000, "language": "hi", "text": "नमस्ते"},
            {"start_ms": 6000, "end_ms": 9000, "language": "en", "text": "hello"},
        ],
        enabled=True,
        transcriber=fake_transcriber,
    )

    assert captured["regions_ms"] == [(1000, 5000)]
    assert captured["window_seconds"] == 30
    assert captured["num_threads"] is None
    assert result["status"] == "completed"
    assert result["segments"][0]["engine"] == "indic-test"


def test_dual_engine_reports_memory_guard_without_failing_whisper() -> None:
    from trading_intelligence.video.indicconformer import IndicConformerInsufficientMemoryError

    def memory_limited(*_args, **_kwargs):
        raise IndicConformerInsufficientMemoryError("low RAM")

    result = run_hindi_candidate_pass(
        Path("audio.wav"),
        [{"start_ms": 0, "end_ms": 10000, "language": "hi", "text": "नमस्ते"}],
        enabled=True,
        transcriber=memory_limited,
    )

    assert result["status"] == "unavailable"
    assert result["reason"] == "low RAM"
