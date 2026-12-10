from pathlib import Path

from trading_intelligence.video import zone_intelligence


def test_zone_analysis_keeps_local_geometry_when_api_key_is_missing(monkeypatch, tmp_path) -> None:
    frame = tmp_path / "frame_000001.jpg"
    frame.write_bytes(b"image")
    monkeypatch.setattr(
        zone_intelligence,
        "detect_line_candidates",
        lambda _path: {"candidate_count": 4, "segments": []},
    )

    result = zone_intelligence.analyze_frame_zones(
        frame, model="meta/muse-ember-1.1:free", api_key=""
    )

    assert result["geometry"]["candidate_count"] == 4
    assert result["ai_status"] == "not_sent"
    assert result["ai_skip_reason"] == "openrouter_api_key_not_configured"


def test_zone_analysis_records_structured_ai_zones(monkeypatch, tmp_path) -> None:
    frame = tmp_path / "frame_000001.jpg"
    frame.write_bytes(b"image")
    expected = {
        "zones": [{"kind": "support", "name": "Support", "confidence": 0.82}],
        "chart_context": "Price is consolidating near support.",
        "uncertain_items": [],
    }
    monkeypatch.setattr(
        zone_intelligence,
        "detect_line_candidates",
        lambda _path: {"candidate_count": 3, "segments": []},
    )
    monkeypatch.setattr(
        zone_intelligence,
        "_openrouter_interpret",
        lambda *_args: expected,
    )

    result = zone_intelligence.analyze_frame_zones(
        frame, model="meta/muse-ember-1.1:free", api_key="test-key"
    )

    assert result["ai_status"] == "sent_and_completed"
    assert result["zones"] == expected["zones"]
    assert result["chart_context"] == expected["chart_context"]
