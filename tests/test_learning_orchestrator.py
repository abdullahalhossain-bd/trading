from __future__ import annotations

from trading_intelligence import learning_orchestrator as orchestrator


def _stub_market_detectors(monkeypatch):
    monkeypatch.setattr(
        orchestrator,
        "analyze_protected_levels",
        lambda candles: {
            "bos_events": [],
            "current_trend": "UNKNOWN",
            "trend_shifts": [],
        },
    )
    monkeypatch.setattr(
        orchestrator, "detect_inducement", lambda candles: {"events": []}
    )
    monkeypatch.setattr(orchestrator, "detect_fvgs", lambda candles: [])
    monkeypatch.setattr(orchestrator, "detect_inversion_fvgs", lambda candles, fvgs: [])
    monkeypatch.setattr(orchestrator, "detect_balanced_price_ranges", lambda fvgs: [])
    monkeypatch.setattr(
        orchestrator, "detect_time_based_liquidity", lambda candles: {"pools": []}
    )
    monkeypatch.setattr(orchestrator, "detect_po3_amd", lambda candles: [])


def _run_pipeline():
    return orchestrator.run_full_video_learning_pipeline(
        video_id=7,
        speaker_id="gold_trader",
        symbol="XAUUSD",
        timeframe="5M",
        transcript_segments=[],
        market_candles=[
            {"timestamp": 1, "open": 1, "high": 2, "low": 0, "close": 1}
        ],
    )


def test_decision_profile_is_reconstructed_once_and_preserved(monkeypatch):
    observations = [object()]
    expected_profile = {"trader_id": "gold_trader", "status": "reconstructed"}
    extraction_calls = []

    def extract(**kwargs):
        extraction_calls.append(kwargs)
        return observations

    def reconstruct(items):
        assert items is observations
        return expected_profile

    monkeypatch.setattr(orchestrator, "extract_decision_observations", extract)
    monkeypatch.setattr(orchestrator, "reconstruct_decision_profile", reconstruct)
    _stub_market_detectors(monkeypatch)

    result = _run_pipeline()

    assert len(extraction_calls) == 1
    assert result["summary"]["decision_profile"] is expected_profile
    assert result["summary"]["safety"]["live_execution_enabled"] is False


def test_empty_decision_evidence_keeps_insufficient_status(monkeypatch):
    monkeypatch.setattr(orchestrator, "extract_decision_observations", lambda **kwargs: [])
    _stub_market_detectors(monkeypatch)

    result = _run_pipeline()

    assert result["summary"]["decision_profile"] == {
        "trader_id": "gold_trader",
        "status": "insufficient_explicit_decision_evidence",
        "live_execution_enabled": False,
    }
