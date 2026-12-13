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
        frame, model="meta/muse-ember-1.1:free", api_key="", backend="openrouter"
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
        frame, model="meta/muse-ember-1.1:free", api_key="test-key", backend="openrouter"
    )

    assert result["ai_status"] == "sent_and_completed"
    assert result["zones"] == expected["zones"]
    assert result["chart_context"] == expected["chart_context"]


def test_zone_memory_reuses_only_matching_symbol_timeframe_and_geometry(tmp_path) -> None:
    from trading_intelligence.video.zone_memory import (
        lookup_known_zones,
        remember_zones,
    )

    memory_path = tmp_path / "zone_memory" / "registry.json"
    geometry = {
        "candidate_count": 2,
        "segments": [
            {"angle_degrees": 0.0, "x1": 0.1, "y1": 0.4, "x2": 0.9, "y2": 0.4, "length_px": 800},
            {"angle_degrees": 0.0, "x1": 0.1, "y1": 0.7, "x2": 0.9, "y2": 0.7, "length_px": 800},
        ],
    }
    interpretation = {
        "zones": [{"kind": "support", "name": "Support", "confidence": 0.91}],
        "chart_context": "Two horizontal levels.",
        "uncertain_items": [],
        "ai_model": "test-model",
    }
    assert remember_zones(
        memory_path,
        symbol="EURUSD",
        timeframe="5m",
        geometry=geometry,
        price_scale_signature="calibration-v1",
        interpretation=interpretation,
        video_id=1,
        frame_index=10,
    )
    reused = lookup_known_zones(
        memory_path,
        symbol="EURUSD",
        timeframe="5m",
        geometry=geometry,
        price_scale_signature="calibration-v1",
    )
    assert reused is not None
    assert reused["zones"] == interpretation["zones"]
    assert (
        lookup_known_zones(
            memory_path,
            symbol="GBPUSD",
            timeframe="5m",
            geometry=geometry,
            price_scale_signature="calibration-v1",
        )
        is None
    )
    assert (
        lookup_known_zones(
            memory_path,
            symbol="EURUSD",
            timeframe="15m",
            geometry=geometry,
            price_scale_signature="calibration-v1",
        )
        is None
    )


def test_zone_memory_does_not_cache_low_confidence_or_missing_context(tmp_path) -> None:
    from trading_intelligence.video.zone_memory import remember_zones

    geometry = {
        "segments": [{"angle_degrees": 0, "x1": 0, "y1": 0.5, "x2": 1, "y2": 0.5, "length_px": 500}]
    }
    low_confidence = {"zones": [{"kind": "support", "confidence": 0.4}]}
    assert not remember_zones(
        tmp_path / "registry.json",
        symbol="EURUSD",
        timeframe="5m",
        geometry=geometry,
        price_scale_signature="calibration-v1",
        interpretation=low_confidence,
        video_id=1,
        frame_index=1,
    )
    assert not remember_zones(
        tmp_path / "registry.json",
        symbol="",
        timeframe="5m",
        geometry=geometry,
        price_scale_signature="calibration-v1",
        interpretation={"zones": [{"kind": "support", "confidence": 0.95}]},
        video_id=1,
        frame_index=1,
    )


def test_zone_analysis_reuses_memory_without_calling_remote_model(monkeypatch, tmp_path) -> None:
    from trading_intelligence.video.zone_memory import remember_zones

    frame = tmp_path / "frame_000020.jpg"
    frame.write_bytes(b"image")
    geometry = {
        "candidate_count": 2,
        "segments": [
            {"angle_degrees": 0.0, "x1": 0.1, "y1": 0.4, "x2": 0.9, "y2": 0.4, "length_px": 800},
            {"angle_degrees": 0.0, "x1": 0.1, "y1": 0.7, "x2": 0.9, "y2": 0.7, "length_px": 800},
        ],
    }
    memory_path = tmp_path / "registry.json"
    remember_zones(
        memory_path,
        symbol="EURUSD",
        timeframe="5m",
        geometry=geometry,
        price_scale_signature="calibration-v1",
        interpretation={"zones": [{"kind": "support", "confidence": 0.9}]},
        video_id=1,
        frame_index=10,
    )
    monkeypatch.setattr(zone_intelligence, "detect_line_candidates", lambda _path: geometry)
    monkeypatch.setattr(
        zone_intelligence,
        "_openrouter_interpret",
        lambda *_args: (_ for _ in ()).throw(AssertionError("remote call should be skipped")),
    )
    result = zone_intelligence.analyze_frame_zones(
        frame,
        model="test-model",
        api_key="test-key",
        symbol="EURUSD",
        timeframe="5m",
        memory_path=memory_path,
        video_id=2,
        frame_index=20,
        price_scale_signature="calibration-v1",
    )
    assert result["ai_status"] == "reused_from_memory"
    assert result["zones"][0]["kind"] == "support"


def test_zone_memory_reuses_small_endpoint_jitter_but_not_different_geometry(tmp_path) -> None:
    from trading_intelligence.video.zone_memory import lookup_known_zones, remember_zones

    path = tmp_path / "registry.json"
    original = {
        "segments": [
            {"x1": 0.10, "y1": 0.40, "x2": 0.90, "y2": 0.40, "angle_degrees": 0.0},
            {"x1": 0.10, "y1": 0.70, "x2": 0.90, "y2": 0.70, "angle_degrees": 0.0},
        ]
    }
    assert remember_zones(
        path,
        symbol="EURUSD",
        timeframe="5m",
        geometry=original,
        price_scale_signature="calibration-v1",
        interpretation={"zones": [{"kind": "support", "confidence": 0.95}]},
        video_id=1,
        frame_index=1,
    )
    slightly_shifted = {
        "segments": [
            {"x1": 0.105, "y1": 0.404, "x2": 0.895, "y2": 0.404, "angle_degrees": 0.0},
            {"x1": 0.105, "y1": 0.704, "x2": 0.895, "y2": 0.704, "angle_degrees": 0.0},
        ]
    }
    reused = lookup_known_zones(
        path,
        symbol="EURUSD",
        timeframe="5m",
        geometry=slightly_shifted,
        price_scale_signature="calibration-v1",
    )
    assert reused is not None
    assert reused["memory_match"] == "verified_near_geometry"
    assert (
        lookup_known_zones(
            path,
            symbol="EURUSD",
            timeframe="5m",
            geometry=slightly_shifted,
            price_scale_signature="different-calibration",
        )
        is None
    )

    materially_different = {
        "segments": [
            {"x1": 0.10, "y1": 0.52, "x2": 0.90, "y2": 0.52, "angle_degrees": 0.0},
            {"x1": 0.10, "y1": 0.82, "x2": 0.90, "y2": 0.82, "angle_degrees": 0.0},
        ]
    }
    assert (
        lookup_known_zones(
            path,
            symbol="EURUSD",
            timeframe="5m",
            geometry=materially_different,
            price_scale_signature="calibration-v1",
        )
        is None
    )


def test_zone_memory_fails_closed_for_missing_extra_or_ambiguous_lines(tmp_path) -> None:
    from trading_intelligence.video.zone_memory import lookup_known_zones, remember_zones

    path = tmp_path / "registry.json"
    geometry = {
        "segments": [
            {"x1": 0.1, "y1": 0.3, "x2": 0.9, "y2": 0.3, "angle_degrees": 0.0},
            {"x1": 0.1, "y1": 0.7, "x2": 0.9, "y2": 0.7, "angle_degrees": 0.0},
        ]
    }
    assert remember_zones(
        path,
        symbol="BTCUSD",
        timeframe="15m",
        geometry=geometry,
        price_scale_signature="calibration-v1",
        interpretation={"zones": [{"kind": "resistance", "confidence": 0.93}]},
        video_id=1,
        frame_index=1,
    )
    missing_line = {"segments": geometry["segments"][:1]}
    extra_line = {
        "segments": geometry["segments"]
        + [{"x1": 0.2, "y1": 0.5, "x2": 0.8, "y2": 0.5, "angle_degrees": 0.0}]
    }
    assert (
        lookup_known_zones(
            path,
            symbol="BTCUSD",
            timeframe="15m",
            geometry=missing_line,
            price_scale_signature="calibration-v1",
        )
        is None
    )
    assert (
        lookup_known_zones(
            path,
            symbol="BTCUSD",
            timeframe="15m",
            geometry=extra_line,
            price_scale_signature="calibration-v1",
        )
        is None
    )
    assert (
        lookup_known_zones(
            path,
            symbol="BTCUSD",
            timeframe="15m",
            geometry={"segments": []},
            price_scale_signature="calibration-v1",
        )
        is None
    )


def test_zone_memory_requires_unique_geometry_match(tmp_path) -> None:
    import json

    from trading_intelligence.video.zone_memory import lookup_known_zones, remember_zones

    path = tmp_path / "registry.json"
    geometry = {
        "segments": [
            {"x1": 0.1, "y1": 0.4, "x2": 0.9, "y2": 0.4, "angle_degrees": 0.0},
            {"x1": 0.1, "y1": 0.7, "x2": 0.9, "y2": 0.7, "angle_degrees": 0.0},
        ]
    }
    assert remember_zones(
        path,
        symbol="XAUUSD",
        timeframe="1h",
        geometry=geometry,
        price_scale_signature="calibration-v1",
        interpretation={"zones": [{"kind": "support", "confidence": 0.9}]},
        video_id=1,
        frame_index=1,
    )
    registry = json.loads(path.read_text(encoding="utf-8"))
    original_key, entry = next(iter(registry["entries"].items()))
    duplicate = dict(entry)
    duplicate["zones"] = [{"kind": "resistance", "confidence": 0.95}]
    registry["entries"]["second-entry"] = duplicate
    path.write_text(json.dumps(registry), encoding="utf-8")

    assert (
        lookup_known_zones(
            path,
            symbol="XAUUSD",
            timeframe="1h",
            geometry=geometry,
            price_scale_signature="calibration-v1",
        )
        is None
    )


def test_zone_memory_never_reuses_without_price_axis_calibration(tmp_path) -> None:
    from trading_intelligence.video.zone_memory import lookup_known_zones, remember_zones

    geometry = {
        "segments": [
            {"x1": 0.1, "y1": 0.4, "x2": 0.9, "y2": 0.4, "angle_degrees": 0.0},
            {"x1": 0.1, "y1": 0.7, "x2": 0.9, "y2": 0.7, "angle_degrees": 0.0},
        ]
    }
    interpretation = {"zones": [{"kind": "support", "confidence": 0.95}]}
    path = tmp_path / "registry.json"

    assert not remember_zones(
        path,
        symbol="EURUSD",
        timeframe="5m",
        geometry=geometry,
        interpretation=interpretation,
        video_id=1,
        frame_index=1,
    )
    assert lookup_known_zones(path, symbol="EURUSD", timeframe="5m", geometry=geometry) is None


def test_zone_analysis_uses_local_ollama_without_api_key(monkeypatch, tmp_path) -> None:
    frame = tmp_path / "frame_000002.jpg"
    frame.write_bytes(b"image")
    expected = {
        "zones": [{"kind": "resistance", "name": "Resistance", "confidence": 0.88}],
        "chart_context": "Price rejected a visible horizontal level.",
        "uncertain_items": [],
    }
    calls = {}
    monkeypatch.setattr(
        zone_intelligence,
        "detect_line_candidates",
        lambda _path: {"candidate_count": 3, "segments": []},
    )
    monkeypatch.setattr(
        zone_intelligence,
        "_ollama_interpret",
        lambda path, model, base_url, timeout: (
            calls.update(path=path, model=model, base_url=base_url, timeout=timeout) or expected
        ),
    )

    result = zone_intelligence.analyze_frame_zones(
        frame,
        model="qwen3-vl:8b",
        api_key="",
        ollama_base_url="https://example.trycloudflare.com",
        timeout_seconds=37,
    )

    assert result["ai_status"] == "sent_and_completed"
    assert result["ai_provider"] == "ollama"
    assert result["zones"] == expected["zones"]
    assert calls == {
        "path": frame,
        "model": "qwen3-vl:8b",
        "base_url": "https://example.trycloudflare.com",
        "timeout": 37,
    }


def test_zone_analysis_respects_ai_review_budget(monkeypatch, tmp_path) -> None:
    frame = tmp_path / "frame_000003.jpg"
    frame.write_bytes(b"image")
    monkeypatch.setattr(
        zone_intelligence,
        "detect_line_candidates",
        lambda _path: {"candidate_count": 3, "segments": []},
    )
    monkeypatch.setattr(
        zone_intelligence,
        "_ollama_interpret",
        lambda *_args: (_ for _ in ()).throw(AssertionError("AI budget must be enforced")),
    )

    result = zone_intelligence.analyze_frame_zones(
        frame, model="qwen3-vl:8b", api_key="", allow_ai=False
    )

    assert result["ai_status"] == "not_sent"
    assert result["ai_skip_reason"] == "ai_review_budget_exhausted"



def test_check_ollama_model_reports_service_and_model_readiness(monkeypatch) -> None:
    import io
    import json

    monkeypatch.setattr(
        zone_intelligence.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: io.BytesIO(
            json.dumps({"models": [{"name": "qwen3-vl:8b"}]}).encode()
        ),
    )

    ready = zone_intelligence.check_ollama_model(
        "http://127.0.0.1:11434", "qwen3-vl:8b"
    )
    missing = zone_intelligence.check_ollama_model(
        "http://127.0.0.1:11434", "llama3.2-vision"
    )

    assert ready["available"] is True
    assert ready["service_available"] is True
    assert missing["available"] is False
    assert missing["reason"] == "ollama_model_not_installed"


def test_check_ollama_model_marks_unreachable_service_retryable(monkeypatch) -> None:
    import urllib.error

    monkeypatch.setattr(
        zone_intelligence.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            urllib.error.URLError("connection refused")
        ),
    )

    result = zone_intelligence.check_ollama_model(
        "http://127.0.0.1:11434", "qwen3-vl:8b"
    )

    assert result["available"] is False
    assert result["reason"] == "ollama_unavailable"


def test_zone_analysis_defers_when_ollama_or_model_is_unavailable(
    monkeypatch, tmp_path
) -> None:
    frame = tmp_path / "frame_000004.jpg"
    frame.write_bytes(b"image")
    monkeypatch.setattr(
        zone_intelligence,
        "detect_line_candidates",
        lambda _path: {"candidate_count": 3, "segments": []},
    )
    monkeypatch.setattr(
        zone_intelligence,
        "_ollama_interpret",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("unavailable Ollama must not receive a request")
        ),
    )

    result = zone_intelligence.analyze_frame_zones(
        frame,
        model="qwen3-vl:8b",
        api_key="",
        backend="ollama",
        ollama_status={
            "available": False,
            "service_available": False,
            "model_available": False,
            "reason": "ollama_unavailable",
        },
    )

    assert result["ai_status"] == "deferred"
    assert result["ai_retryable"] is True
    assert result["ai_skip_reason"] == "ollama_unavailable"


def test_zone_analysis_retries_transient_ollama_failure(monkeypatch, tmp_path) -> None:
    frame = tmp_path / "frame_000005.jpg"
    frame.write_bytes(b"image")
    expected = {"zones": [{"kind": "support", "confidence": 0.9}]}
    calls = {"count": 0}
    monkeypatch.setattr(
        zone_intelligence,
        "detect_line_candidates",
        lambda _path: {"candidate_count": 3, "segments": []},
    )

    def flaky_ollama(*_args):
        calls["count"] += 1
        if calls["count"] == 1:
            raise zone_intelligence.ZoneAnalysisUnavailable("temporary timeout")
        return expected

    monkeypatch.setattr(zone_intelligence, "_ollama_interpret", flaky_ollama)

    result = zone_intelligence.analyze_frame_zones(
        frame,
        model="qwen3-vl:8b",
        api_key="",
        backend="ollama",
        max_retries=1,
    )

    assert calls["count"] == 2
    assert result["ai_status"] == "sent_and_completed"
    assert result["ai_attempts"] == 2
    assert result["ai_retryable"] is False
