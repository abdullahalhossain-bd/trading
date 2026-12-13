from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Trading Intelligence Platform"
    app_env: str = "development"
    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"
    database_url: str = "sqlite:///./data/trading_intelligence.db"
    video_storage_dir: str = "data/videos"
    max_video_upload_mb: int = Field(default=2048, ge=1, le=20480)
    speech_model_size: str = "base"
    speech_backend: str = "local"
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_whisper_model: str = "whisper-large-v3-turbo"
    speech_device: str = "cpu"
    speech_compute_type: str = "int8"
    speech_beam_size: int = Field(default=1, ge=1, le=10)
    speech_cpu_threads: int = Field(default=6, ge=1, le=8)
    speech_parallel_workers: int = Field(default=1, ge=1, le=12)
    speech_min_available_ram_mb: int = Field(default=1536, ge=512, le=32768)
    speech_vad_filter: bool = True
    speech_word_timestamps: bool = True
    speech_chunk_seconds: int = Field(default=300, ge=30, le=900)
    speech_indic_enabled: bool = True
    speech_indic_window_seconds: int = Field(default=30, ge=5, le=60)
    video_parallel_workers: int = Field(default=1, ge=1, le=12)
    video_muse_review_max_frames_per_chunk: int = Field(default=5, ge=0, le=50)
    video_job_lease_seconds: int = Field(default=300, ge=5, le=3600)
    video_job_poll_interval_seconds: float = Field(default=2.0, ge=0.1, le=60)
    video_job_max_attempts: int = Field(default=3, ge=1, le=10)
    video_job_max_concurrent: int = Field(default=1, ge=1, le=4)
    video_job_max_ram_mb: int = Field(default=8192, ge=512, le=65536)
    video_job_cpu_cores: int = Field(default=4, ge=1, le=64)
    video_min_free_disk_mb: int = Field(default=5120, ge=64, le=65536)
    video_ffmpeg_threads: int = Field(default=2, ge=1, le=16)
    video_ffmpeg_timeout_seconds: int = Field(default=600, ge=10, le=7200)
    video_muse_backend: str = "cloud"
    video_muse_timeout_seconds: int = Field(default=120, ge=5, le=180)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_vision_model: str = "qwen3-vl:8b"
    ollama_text_model: str = "qwen3:14b"
    transcript_llm_backend: str = "cloud"
    ollama_text_analysis_enabled: bool = True
    ollama_text_timeout_seconds: int = Field(default=180, ge=5, le=600)
    ollama_text_max_segments: int = Field(default=80, ge=1, le=200)
    ollama_text_max_characters: int = Field(default=12000, ge=100, le=50000)
    ollama_text_chunk_segments: int = Field(default=40, ge=1, le=80)
    ollama_text_num_predict: int = Field(default=4096, ge=256, le=8192)
    ollama_text_max_retries: int = Field(default=1, ge=0, le=2)
    openrouter_api_key: str = ""
    openrouter_zone_model: str = "meta/muse-ember-1.1:free"
    openrouter_muse_model: str = "meta/muse-ember-1.1:free"
    zone_review_api_keys: dict[str, str] = Field(default_factory=dict)

    @property
    def is_development(self) -> bool:
        return self.app_env.lower() == "development"

    def ensure_local_data_directory(self) -> None:
        """Create the local SQLite parent directory when applicable."""
        prefix = "sqlite:///"
        if self.database_url.startswith(prefix):
            raw_path = self.database_url.removeprefix(prefix)
            if raw_path and raw_path != ":memory:":
                Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
