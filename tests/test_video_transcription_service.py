import wave
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from trading_intelligence.video import transcription


class _Session:
    def __init__(self, video):
        self.video = video
        self.committed = False

    def get(self, model, video_id):
        return self.video if video_id == self.video.id else None

    def commit(self):
        self.committed = True

    def rollback(self):
        pass


def test_transcribe_video_uses_explicit_model_and_persists_transcript(tmp_path, monkeypatch):
    monkeypatch.delenv("USE_CLOUD_WHISPER", raising=False)
    video = SimpleNamespace(
        id=7,
        storage_uri="local-video://sample.mp4",
        metadata_json={},
        language=None,
    )
    session = _Session(video)
    storage_root = tmp_path / "videos"
    storage_root.mkdir()
    captured = {}

    class _Storage:
        root = storage_root

        def resolve_uri(self, uri):
            assert uri == video.storage_uri
            return tmp_path / "source.mp4"

    def fake_extract_audio(source_path, output_path):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(b"\\x01\\x00" * 16000)
        return output_path

    def fake_transcribe_audio(audio_path, **kwargs):
        captured.update(kwargs)
        return {
            "language": "en",
            "language_probability": 0.99,
            "chunk_languages": [{"chunk_index": 0, "language": "en"}],
            "word_timestamps": True,
            "segments": [
                {
                    "start_ms": 0,
                    "end_ms": 1000,
                    "text": "gold",
                    "words": [
                        {
                            "start_ms": 100,
                            "end_ms": 700,
                            "text": "gold",
                            "probability": 0.99,
                        }
                    ],
                }
            ],
        }

    monkeypatch.setattr(transcription, "VideoStorage", _Storage)
    monkeypatch.setattr(transcription, "extract_audio", fake_extract_audio)
    monkeypatch.setattr(transcription, "transcribe_audio", fake_transcribe_audio)
    monkeypatch.setattr(transcription, "append_audit", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "trading_intelligence.video.speech_runtime.low_memory_profile",
        lambda **kwargs: {
            "available_ram_mb": 4096,
            "chunk_seconds": 300,
            "parallel_workers": 1,
            "min_available_ram_mb": 1536,
            "low_memory_mode": False,
        },
    )
    monkeypatch.setattr(
        transcription,
        "get_settings",
        lambda: SimpleNamespace(
            speech_device="cpu",
            speech_compute_type="int8",
            speech_chunk_seconds=300,
            speech_beam_size=1,
            speech_cpu_threads=6,
            speech_parallel_workers=1,
            speech_vad_filter=True,
            speech_min_available_ram_mb=1536,
        ),
    )

    result = transcription.transcribe_video(video.id, session, model_size="base")

    assert callable(captured.pop("progress_callback"))
    assert captured == {
        "model_size": "base",
        "language": None,
        "device": "cpu",
        "compute_type": "int8",
        "chunk_seconds": 300,
        "beam_size": 1,
        "cpu_threads": 6,
        "parallel_workers": 1,
        "vad_filter": True,
        "word_timestamps": True,
        "min_available_ram_mb": 1536,
        "language_hints": ("bn", "hi", "en"),
        "detection_sample_chunks": 6,
        "chunk_override_threshold": 0.85,
        "language_window_seconds": 20,
        "language_switch_threshold": 0.7,
        "checkpoint_dir": storage_root / "processed/video_7/audio/transcription_chunks",
    }
    assert result["model"] == "base"
    assert result["segment_count"] == 1
    assert result["quality"]["word_count"] == 1
    assert result["quality"]["word_alignment_coverage"] == 1.0
    assert result["status"] == "completed"
    assert session.committed is True
    assert video.metadata_json["transcription"]["model"] == "base"
    assert video.metadata_json["transcription"]["chunk_count"] == 1
    assert video.metadata_json["transcription"]["checkpointing"] == "enabled"
    assert (storage_root / "processed/video_7/audio/transcript.json").is_file()


@pytest.mark.parametrize(
    ("error_type", "expected_status"),
    [
        (transcription.InsufficientMemoryError, 503),
        (transcription.SpeechRecognitionBusyError, 409),
    ],
)
def test_transcribe_video_maps_asr_admission_errors(
    tmp_path, monkeypatch, error_type, expected_status
):
    monkeypatch.delenv("USE_CLOUD_WHISPER", raising=False)
    video = SimpleNamespace(
        id=8,
        storage_uri="local-video://sample.mp4",
        metadata_json={},
        language=None,
    )
    session = _Session(video)
    storage_root = tmp_path / "videos"
    storage_root.mkdir()

    class _Storage:
        root = storage_root

        def resolve_uri(self, _uri):
            return tmp_path / "source.mp4"

    def fake_extract_audio(_source_path, output_path):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(b"\x01\x00" * 16000)
        return output_path

    def fail_transcription(*_args, **_kwargs):
        raise error_type("ASR admission blocked")

    monkeypatch.setattr(transcription, "VideoStorage", _Storage)
    monkeypatch.setattr(transcription, "extract_audio", fake_extract_audio)
    monkeypatch.setattr(transcription, "transcribe_audio", fail_transcription)
    monkeypatch.setattr(
        transcription,
        "get_settings",
        lambda: SimpleNamespace(
            speech_device="cpu",
            speech_compute_type="int8",
            speech_chunk_seconds=300,
            speech_beam_size=1,
            speech_cpu_threads=6,
            speech_parallel_workers=1,
            speech_vad_filter=True,
            speech_min_available_ram_mb=1536,
        ),
    )

    with pytest.raises(HTTPException) as error:
        transcription.transcribe_video(video.id, session, model_size="base")

    assert error.value.status_code == expected_status
