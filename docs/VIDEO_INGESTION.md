# Historical video ingestion

This milestone provides local video upload, file integrity checks, media probing and frame
sampling. It does not execute trades or infer a trading strategy.

## Free/open-source components

- FFmpeg/ffprobe: video container probing and timestamp-based frame extraction.
  Upstream: https://github.com/FFmpeg/FFmpeg
- OpenCV: optional frame decoding and basic image-quality measurements.
  Upstream: https://github.com/opencv/opencv

No cloud processing or paid API is used.

## Install FFmpeg on Windows

Install a free FFmpeg distribution from a trusted source, add its `bin` directory to PATH,
then open a new PowerShell window and verify:

```powershell
ffmpeg -version
ffprobe -version
```

FFmpeg is an external executable, not a Python package dependency. Its license depends on
the build configuration: upstream is generally LGPL, while enabling optional GPL components
changes the applicable terms. Do not redistribute a bundled FFmpeg binary without reviewing
that build's exact configuration and notices.

## Install Python dependencies

```powershell
pip install -e ".[dev,video]"
```

OpenCV is optional for this ingestion stage. FFmpeg command-line tools are required for
probing and frame extraction.

## Upload a video

Start the local API:

```powershell
uvicorn trading_intelligence.api.main:app --reload
```

Open `http://127.0.0.1:8000/docs` and use:

1. `POST /api/v1/videos/upload` — upload an MP4/MOV/M4V/MKV/WebM file.
2. `POST /api/v1/videos/{video_id}/probe` — read duration, container and stream metadata.
3. `POST /api/v1/videos/{video_id}/extract-frames` — sample frames at a chosen FPS.
4. Optionally install OpenCV with `pip install -e ".[video]"` and call
   `POST /api/v1/videos/{video_id}/inspect-frames` for basic image-quality measurements.

The default maximum upload size is 2048 MiB. Set `MAX_VIDEO_UPLOAD_MB` to change it.
Set `VIDEO_STORAGE_DIR` to change the local storage directory. Keep the API bound to
localhost; authentication is not yet implemented.

## Data integrity and timestamps

The uploaded file receives a generated storage filename and SHA-256 digest. The original
filename is metadata only and is never used as a filesystem path. Extracted frames are
written under `data/videos/processed/video_<id>/frames`. The current frame sampling
timestamp is derived from the requested constant sampling rate; exact source PTS mapping
for variable-frame-rate video is a later synchronization task.

## Current limitations

- Audio extraction and speech transcription are not included yet.
- OCR and full chart understanding are not included yet.
- Frame quality metrics are not trading signals.
- Uploaded files are not trusted until the media probe succeeds.
- No broker connection or trade execution is part of this module.
