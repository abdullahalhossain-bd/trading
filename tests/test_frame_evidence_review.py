from datetime import datetime
from pathlib import Path

from trading_intelligence.video import frame_evidence_review as review_module
from trading_intelligence.video.frame_evidence_review import review_frame_evidence
from trading_intelligence.video.market_data import MetaTrader5HistoricalCandleProvider
from trading_intelligence.video.muse_visual_review import review_uncertain_chart_frame



class FakeCandleProvider:
    def __init__(self) -> None:
        self.calls = []

    def fetch_candles(self, **kwargs):
        self.calls.append(kwargs)
        return [
            {
                "open_time": "2026-12-10T10:00:00+00:00",
                "open": 4200,
                "high": 4210,
                "low": 4190,
                "close": 4205,
                "volume": 10,
            }
        ]


class FakeMT5Adapter:
    def __init__(self) -> None:
        self.connected = False
        self.closed = False

    def connect(self):
        self.connected = True

    def candles_range(self, **kwargs):
        return [
            {
                "timestamp": "2026-12-10T10:00:00+00:00",
                "open": 4200,
                "high": 4210,
                "low": 4190,
                "close": 4205,
                "real_volume": 10,
            }
        ]

    def close(self):
        self.closed = True


def test_frame_review_uses_candle_as_context_and_calls_muse(monkeypatch) -> None:
    provider = FakeCandleProvider()
    seen = {}
    monkeypatch.setattr(
        review_module,
        "review_uncertain_chart_frame",
        lambda *args, **kwargs: (
            seen.update(kwargs)
            or {
                "status": "completed",
                "review_status": "ai_explanation_only",
            }
        ),
    )
    result = review_frame_evidence(
        image_path=Path("frame.jpg"),
        frame_timestamp_ms=60_000,
        recording_started_at="2026-12-10T10:00:00+00:00",
        exchange_timezone="UTC",
        symbol="XAUUSD",
        timeframe="M5",
        timeframe_seconds=300,
        ocr_candidates=[{"pixel_y": 220, "price": 4480, "confidence": 0.6}],
        rejection_reason="robust_fit_rejected",
        candle_provider=provider,
        muse_api_key="test-key",
        muse_model="meta/muse-ember-1.1:free",
        frame_pts_mapping_status="mapped",
    )

    assert provider.calls[0]["symbol"] == "XAUUSD"
    assert result["historical_candle"]["status"] == "matched"
    assert result["ocr_candidates_with_market_context"][0]["price"] == 4480
    assert result["muse_visual_review"]["status"] == "completed"
    assert seen["model"] == "meta/muse-ember-1.1:free"
    assert result["safety"]["ground_truth_created"] is False


def test_upload_time_and_unmapped_pts_never_claim_exact_market_time(monkeypatch) -> None:
    provider = FakeCandleProvider()
    monkeypatch.setattr(
        review_module,
        "review_uncertain_chart_frame",
        lambda *args, **kwargs: {"status": "skipped"},
    )
    result = review_frame_evidence(
        image_path="frame.jpg",
        frame_timestamp_ms=0,
        upload_published_at="2026-12-10T10:00:00+00:00",
        allow_upload_time_proxy=True,
        exchange_timezone="UTC",
        symbol="BTCUSD",
        timeframe="M1",
        timeframe_seconds=60,
        ocr_candidates=[],
        rejection_reason="no_axis_labels",
        candle_provider=provider,
        frame_pts_mapping_status="not_available",
    )

    assert result["market_time"]["market_time_exact"] is False
    assert result["market_time"]["status"] == "provisional_frame_timeline"
    assert result["historical_candle"]["status"] == "matched"


def test_mt5_provider_normalizes_timestamp_and_volume() -> None:
    adapter = FakeMT5Adapter()
    provider = MetaTrader5HistoricalCandleProvider(adapter=adapter)
    rows = provider.fetch_candles(
        symbol="XAUUSD",
        start_utc=datetime.fromisoformat("2026-12-10T10:00:00+00:00"),
        end_utc=datetime.fromisoformat("2026-12-10T10:05:00+00:00"),
        timeframe="M5",
    )

    assert adapter.connected is True
    assert rows[0]["open_time"] == "2026-12-10T10:00:00+00:00"
    assert rows[0]["volume"] == 10
    provider.close()
    assert adapter.closed is True


def test_muse_skips_cleanly_when_openrouter_key_is_missing(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("VIDEO_MUSE_BACKEND", "openrouter")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"test-image")
    result = review_uncertain_chart_frame(
        frame,
        ocr_candidates=[],
        rejection_reason="ambiguous_axis",
        api_key="",
    )
    assert result["status"] == "skipped"
    assert result["reason"] == "OPENROUTER_API_KEY_not_configured"


def test_candle_provider_failure_does_not_block_muse_review(monkeypatch) -> None:
    class BrokenProvider:
        def fetch_candles(self, **kwargs):
            raise RuntimeError("terminal disconnected")

    monkeypatch.setattr(
        review_module,
        "review_uncertain_chart_frame",
        lambda *args, **kwargs: {"status": "completed"},
    )
    result = review_frame_evidence(
        image_path="frame.jpg",
        frame_timestamp_ms=60_000,
        recording_started_at="2026-12-10T10:00:00+00:00",
        exchange_timezone="UTC",
        symbol="XAUUSD",
        timeframe="M5",
        timeframe_seconds=300,
        ocr_candidates=[],
        rejection_reason="robust_fit_rejected",
        candle_provider=BrokenProvider(),
        frame_pts_mapping_status="mapped",
    )

    assert result["historical_candle"]["status"] == "failed"
    assert result["muse_visual_review"]["status"] == "completed"


def test_muse_budget_can_skip_remote_review_without_losing_candle_context(monkeypatch) -> None:
    provider = FakeCandleProvider()

    def unexpected_muse_call(*args, **kwargs):
        raise AssertionError("Muse must not be called")

    monkeypatch.setattr(
        review_module,
        "review_uncertain_chart_frame",
        unexpected_muse_call,
    )
    result = review_frame_evidence(
        image_path="frame.jpg",
        frame_timestamp_ms=60_000,
        recording_started_at="2026-12-10T10:00:00+00:00",
        exchange_timezone="UTC",
        symbol="XAUUSD",
        timeframe="M5",
        timeframe_seconds=300,
        ocr_candidates=[],
        rejection_reason="robust_fit_rejected",
        candle_provider=provider,
        frame_pts_mapping_status="mapped",
        allow_muse_review=False,
    )

    assert result["historical_candle"]["status"] == "matched"
    assert result["muse_visual_review"]["reason"] == "review_budget_exhausted"


def test_invalid_market_timezone_does_not_suppress_muse_explanation(monkeypatch) -> None:
    monkeypatch.setattr(
        review_module,
        "review_uncertain_chart_frame",
        lambda *args, **kwargs: {"status": "completed"},
    )
    result = review_frame_evidence(
        image_path="frame.jpg",
        frame_timestamp_ms=0,
        recording_started_at="2026-12-10T10:00:00+00:00",
        exchange_timezone="Not/A_Real_Zone",
        symbol="XAUUSD",
        timeframe="M5",
        timeframe_seconds=300,
        ocr_candidates=[],
        rejection_reason="ambiguous_axis",
        frame_pts_mapping_status="mapped",
    )

    assert result["market_time"]["status"] == "unresolved"
    assert result["historical_candle"]["status"] == "unavailable"
    assert result["muse_visual_review"]["status"] == "completed"


def test_local_ollama_vision_review_needs_no_api_key(tmp_path, monkeypatch):
    import json

    from trading_intelligence.video import muse_visual_review

    image = tmp_path / "frame.jpg"
    image.write_bytes(b"fake-jpeg")
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {"message": {"content": '{"visible_axis_labels": ["4200"]}'}}
            ).encode()

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data.decode())
        return FakeResponse()

    monkeypatch.setenv("VIDEO_MUSE_BACKEND", "ollama")
    monkeypatch.setenv("OLLAMA_VISION_MODEL", "qwen3-vl:8b")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(muse_visual_review, "urlopen", fake_urlopen)

    result = review_uncertain_chart_frame(
        image,
        ocr_candidates=[{"pixel_y": 200, "price": 4200}],
        rejection_reason="ambiguous_axis",
    )

    assert result["status"] == "completed"
    assert result["provider"] == "ollama"
    assert result["model"] == "qwen3-vl:8b"
    assert captured["url"].endswith("/api/chat")
    assert captured["payload"]["messages"][0]["images"]
    assert result["ground_truth_created"] is False


def test_selected_frame_review_attaches_closed_candle_smc_context(monkeypatch):
    from datetime import UTC, timedelta

    class HistoryProvider:
        def fetch_candles(self, **kwargs):
            start = datetime(2026, 12, 10, 10, 0, tzinfo=UTC)
            rows = []
            for index in range(21):
                opened = start + timedelta(minutes=index)
                base = 4200 + (index % 5) * 2
                rows.append(
                    {
                        "open_time": opened.isoformat(),
                        "open": base,
                        "high": base + 4,
                        "low": base - 4,
                        "close": base + (1 if index % 2 else -1),
                        "volume": 10,
                    }
                )
            return rows

    monkeypatch.setattr(
        review_module,
        "review_uncertain_chart_frame",
        lambda *args, **kwargs: {"status": "not_needed"},
    )
    result = review_frame_evidence(
        image_path="frame.jpg",
        frame_timestamp_ms=20 * 60_000,
        recording_started_at="2026-12-10T10:00:00+00:00",
        exchange_timezone="UTC",
        symbol="XAUUSD",
        timeframe="M1",
        timeframe_seconds=60,
        ocr_candidates=[],
        rejection_reason=None,
        candle_provider=HistoryProvider(),
        frame_pts_mapping_status="mapped",
        allow_muse_review=False,
        analyze_structure=True,
        dealing_range={"high": 4300, "low": 4100},
        fibonacci_anchors={
            "anchor_a_price": 4100,
            "anchor_b_price": 4300,
            "ratios": [0.5, 0.618],
        },
    )

    structure = result["historical_candle"]["market_structure"]
    assert structure["status"] == "analyzed"
    assert structure["market_time_exact"] is True
    assert structure["closed_candle_count"] == 20
    assert structure["excluded_unclosed_count"] == 1
    assert structure["premium_discount"]["status"] == "calculated_from_explicit_range"
    assert structure["fibonacci"]["status"] == "calculated_from_explicit_anchors"


def test_ambiguous_duplicate_candles_skip_market_structure_analysis(monkeypatch) -> None:
    class DuplicateProvider:
        def fetch_candles(self, **kwargs):
            candle = {
                "open_time": "2026-12-10T10:00:00+00:00",
                "open": 4200,
                "high": 4210,
                "low": 4190,
                "close": 4205,
                "volume": 10,
            }
            return [candle, {**candle, "close": 4206}]

    monkeypatch.setattr(
        review_module,
        "review_uncertain_chart_frame",
        lambda *args, **kwargs: {"status": "not_needed"},
    )
    result = review_frame_evidence(
        image_path="frame.jpg",
        frame_timestamp_ms=60_000,
        recording_started_at="2026-12-10T10:00:00+00:00",
        exchange_timezone="UTC",
        symbol="XAUUSD",
        timeframe="M5",
        timeframe_seconds=300,
        ocr_candidates=[],
        rejection_reason=None,
        candle_provider=DuplicateProvider(),
        frame_pts_mapping_status="mapped",
        allow_muse_review=False,
        analyze_structure=True,
    )

    assert result["historical_candle"]["status"] == "ambiguous"
    assert "market_structure" not in result["historical_candle"]
