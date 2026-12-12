from sqlalchemy import create_engine, inspect, text

from trading_intelligence.core.settings import get_settings


def test_alembic_migrations_create_job_stage_and_event_idempotency_schema(monkeypatch, tmp_path):
    from alembic import command
    from alembic.config import Config

    database_path = tmp_path / "migrated.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    get_settings.cache_clear()
    try:
        config = Config("alembic.ini")
        command.upgrade(config, "head")

        engine = create_engine(database_url)
        try:
            inspector = inspect(engine)
            tables = set(inspector.get_table_names())
            assert "video_processing_jobs" in tables
            assert "video_processing_stages" in tables
            assert "video_events" in tables
            assert "video_worker_slots" in tables
            validation_columns = {
                column["name"] for column in inspector.get_columns("definition_validation_runs")
            }
            assert "dataset_sha256" in validation_columns
            assert {
                "definition_candidates",
                "definition_evidence",
                "definition_examples",
                "definition_validation_runs",
                "definition_approvals",
            }.issubset(tables)
            video_indexes = {index["name"] for index in inspector.get_indexes("videos")}
            assert "ix_videos_sha256" in video_indexes
            event_columns = {column["name"] for column in inspector.get_columns("video_events")}
            assert "idempotency_key" in event_columns
            stage_columns = {
                column["name"] for column in inspector.get_columns("video_processing_stages")
            }
            assert {
                "job_id",
                "stage_name",
                "input_fingerprint",
                "output_artifacts",
                "result_json",
            }.issubset(stage_columns)
            with engine.connect() as connection:
                slots = connection.execute(
                    text("SELECT slot_number FROM video_worker_slots ORDER BY slot_number")
                ).all()
            assert len(slots) == 4
        finally:
            engine.dispose()
    finally:
        get_settings.cache_clear()
