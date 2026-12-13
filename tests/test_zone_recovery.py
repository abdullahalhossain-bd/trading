import json
from types import SimpleNamespace

from trading_intelligence.video import zone_recovery


def test_retry_deferred_zone_analysis_updates_only_failed_ai_frames(monkeypatch, tmp_path) -> None:
    video_dir = tmp_path / "processed" / "video_4"
    frame_dir = video_dir / "frames"
    analysis_dir = video_dir / "zone_analysis"
    frame_dir.mkdir(parents=True)
    analysis_dir.mkdir(parents=True)
    (frame_dir / "frame_000010.jpg").write_bytes(b"frame")
    chunk_path = analysis_dir / "chunk_0000.json"
    chunk_path.write_text(
        json.dumps(
            {
                "video_id": 4,
                "chunk_index": 0,
                "start_frame": 1,
                "end_frame": 20,
                "frames": [
                    {
                        "frame": "frame_000010.jpg",
                        "chunk_index": 0,
                        "timestamp_ms": 900,
                        "ai_status": "sent_but_failed",
                        "ai_retryable": True,
                        "geometry": {"candidate_count": 2, "segments": []},
                        "price_axis_mapping": {"status": "unavailable"},
                    },
                    {
                        "frame": "frame_000011.jpg",
                        "chunk_index": 0,
                        "timestamp_ms": 1000,
                        "ai_status": "sent_and_completed",
                        "zones": [{"kind": "support", "confidence": 0.9}],
                    },
                ],
                "summary": {"ai_frames_failed": 1, "ai_frames_completed": 1},
            }
        ),
        encoding="utf-8",
    )

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def get(self, *_args):
            return None

        def commit(self):
            return None

    captured_states = []
    monkeypatch.setattr(
        zone_recovery,
        "get_settings",
        lambda: SimpleNamespace(
            video_muse_backend="ollama",
            ollama_base_url="http://127.0.0.1:11434",
            ollama_vision_model="qwen3-vl:8b",
            ollama_healthcheck_timeout_seconds=5,
            video_muse_timeout_seconds=30,
            ollama_vision_max_retries=1,
        ),
    )
    monkeypatch.setattr(
        zone_recovery,
        "check_ollama_model",
        lambda *_args, **_kwargs: {"available": True, "service_available": True},
    )
    monkeypatch.setattr(
        zone_recovery, "VideoStorage", lambda: SimpleNamespace(root=tmp_path)
    )
    monkeypatch.setattr(zone_recovery, "_zone_memory_context", lambda _video_id: ("", "", ""))
    monkeypatch.setattr(
        zone_recovery,
        "get_session_factory",
        lambda: (lambda: FakeSession()),
    )
    monkeypatch.setattr(
        zone_recovery,
        "_persist_chunk_state",
        lambda *args: captured_states.append(args),
    )
    monkeypatch.setattr(
        zone_recovery,
        "_upsert_video_event",
        lambda *_args: None,
    )

    def recover(frame_path, **kwargs):
        assert kwargs["geometry"] == {"candidate_count": 2, "segments": []}
        return {
            "frame": frame_path.name,
            "geometry": kwargs["geometry"],
            "ai_status": "sent_and_completed",
            "ai_retryable": False,
            "ai_attempts": 1,
            "ai_model": "qwen3-vl:8b",
            "ai_provider": "ollama",
            "zones": [{"kind": "resistance", "name": "Resistance", "confidence": 0.91}],
            "chart_context": "Price rejected resistance.",
            "uncertain_items": [],
        }

    monkeypatch.setattr(zone_recovery, "analyze_frame_zones", recover)

    result = zone_recovery.retry_deferred_zone_analysis(4)

    saved = json.loads(chunk_path.read_text(encoding="utf-8"))
    assert result["status"] == "completed"
    assert result["retried_frames"] == 1
    assert result["successful_frames"] == 1
    assert saved["frames"][0]["ai_status"] == "sent_and_completed"
    assert saved["frames"][0]["timestamp_ms"] == 900
    assert saved["frames"][0]["price_axis_mapping"] == {"status": "unavailable"}
    assert saved["frames"][1]["ai_status"] == "sent_and_completed"
    assert captured_states[0][1] == 0
    assert captured_states[0][3]["status"] == "completed"
