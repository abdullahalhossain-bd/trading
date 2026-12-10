from pathlib import Path
from types import SimpleNamespace

from scripts import benchmark_speech
from trading_intelligence.video import speech


def test_auto_language_uses_matching_trading_prompt(monkeypatch, tmp_path):
    decoded = object()
    monkeypatch.setattr(speech, "_decode_audio", lambda path: decoded)
    calls = []

    class FakeModel:
        def detect_language(self, **kwargs):
            calls.append(kwargs)
            assert kwargs["audio"] is decoded
            return "bn", 0.93, []

    language, prompt = benchmark_speech._resolve_language_and_prompt(
        FakeModel(), tmp_path / "sample.wav", "auto", "trading"
    )

    assert language == "bn"
    assert prompt == speech._initial_prompt("bn", "trading")
    assert prompt != speech.TRADING_TERMINOLOGY_PROMPT
    assert len(calls) == 1


def test_auto_language_none_mode_disables_prompt(monkeypatch, tmp_path):
    monkeypatch.setattr(speech, "_decode_audio", lambda path: object())

    class FakeModel:
        def detect_language(self, **kwargs):
            return "hi", 0.94, []

    language, prompt = benchmark_speech._resolve_language_and_prompt(
        FakeModel(), tmp_path / "sample.wav", "auto", "none"
    )

    assert language == "hi"
    assert prompt is None


def test_explicit_language_skips_detection_and_uses_language_prompt(tmp_path):
    class FakeModel:
        def detect_language(self, **kwargs):
            raise AssertionError("explicit language must not trigger auto-detection")

    language, prompt = benchmark_speech._resolve_language_and_prompt(
        FakeModel(), Path(tmp_path) / "sample.wav", "ur", "trading"
    )

    assert language == "ur"
    assert prompt == speech._initial_prompt("ur", "trading")
