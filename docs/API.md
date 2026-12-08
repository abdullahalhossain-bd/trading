# Local API — Phase 2

Base URL: `http://127.0.0.1:8000`

Interactive OpenAPI documentation: `/docs`

All data endpoints are prefixed with `/api/v1`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/traders` | List traders |
| POST | `/traders` | Register a trader |
| GET | `/traders/{id}` | Read trader details |
| PATCH | `/traders/{id}` | Update trader metadata/status |
| GET | `/video-sources` | List registered sources |
| POST | `/video-sources` | Register upload/YouTube/stream source metadata |
| GET | `/videos` | List video records |
| POST | `/videos` | Register a video record |
| POST | `/videos/upload` | Upload a local video with SHA-256 checksum |
| POST | `/videos/{id}/probe` | Probe local media metadata using ffprobe |
| POST | `/videos/{id}/extract-frames` | Extract timestamp-sampled JPEG frames using FFmpeg |
| POST | `/videos/{id}/inspect-frames` | Inspect frame dimensions and basic visual quality using optional OpenCV |
| GET | `/video-events` | List timestamped video events |
| POST | `/video-events` | Add a timestamped video event |
| GET | `/evidence` | List evidence records |
| POST | `/evidence` | Add evidence; verification defaults to `unverified` |
| GET | `/strategies` | List strategies |
| POST | `/strategies` | Register a trader strategy |
| GET | `/strategies/{id}/versions` | List strategy versions |
| POST | `/strategies/{id}/versions` | Create a new immutable-by-API version |
| GET | `/audit-logs` | Read the latest 500 audit records |
| GET | `/audit-logs/verify` | Recompute and verify the complete hash chain |

## Video ingestion

Install FFmpeg and ffprobe on the local machine. Install the optional Python vision
dependency with `pip install -e ".[video]"`. Upload size and storage location are
controlled by `MAX_VIDEO_UPLOAD_MB` and `VIDEO_STORAGE_DIR`.

See [VIDEO_INGESTION.md](VIDEO_INGESTION.md) for setup and limitations.

## Integrity and safety

- Writes and their audit entries are committed in the same database transaction.
- Audit entries are SHA-256 hash-linked in insertion order.
- Strategy versions have no update or delete API.
- Evidence starts as `unverified`; API creation does not imply validation.
- No broker execution endpoints exist in this milestone.
- The API currently has no authentication. Keep it on localhost and do not expose it publicly.
- Apply database migrations before starting data entry:

```powershell
alembic upgrade head
alembic current
pytest
ruff check .
ruff format --check .
```

The audit hash chain is tamper-evident only within the integrity assumptions of the local
database and application process. It is not a substitute for externally protected backups,
database access controls, or independent audit storage.
