"""Bounded, reconnecting capture loop for live video sources.

The capture object is deliberately injected so RTSP, camera, file-tail, and test
adapters can share the same lifecycle without coupling orchestration to OpenCV.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class CaptureAdapter(Protocol):
    def isOpened(self) -> bool: ...

    def read(self) -> tuple[bool, Any]: ...

    def release(self) -> None: ...


@dataclass(frozen=True)
class LiveCaptureConfig:
    queue_size: int = 8
    reconnect_initial_seconds: float = 0.5
    reconnect_max_seconds: float = 15.0

    def __post_init__(self) -> None:
        if isinstance(self.queue_size, bool) or not isinstance(self.queue_size, int):
            raise ValueError("queue_size must be a positive integer.")
        if self.queue_size < 1:
            raise ValueError("queue_size must be a positive integer.")
        for name, value in (
            ("reconnect_initial_seconds", self.reconnect_initial_seconds),
            ("reconnect_max_seconds", self.reconnect_max_seconds),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite positive number.")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number.")
        if self.reconnect_max_seconds < self.reconnect_initial_seconds:
            raise ValueError(
                "reconnect_max_seconds must be >= reconnect_initial_seconds."
            )


@dataclass(frozen=True)
class CapturedFrame:
    sequence: int
    frame: Any
    captured_at_utc: datetime
    captured_at_monotonic: float


class LiveVideoCapture:
    """Read frames on a background thread, keeping only the newest bounded window."""

    def __init__(
        self,
        source: str | int,
        capture_factory,
        *,
        config: LiveCaptureConfig = LiveCaptureConfig(),
    ) -> None:
        self.source = source
        self.capture_factory = capture_factory
        self.config = config
        self._frames: queue.Queue[CapturedFrame] = queue.Queue(maxsize=config.queue_size)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sequence = 0
        self._dropped_frames = 0
        self._reconnects = 0
        self._state_lock = threading.Lock()

    @property
    def dropped_frames(self) -> int:
        with self._state_lock:
            return self._dropped_frames

    @property
    def reconnects(self) -> int:
        with self._state_lock:
            return self._reconnects

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="live-video-capture",
            daemon=True,
        )
        self._thread.start()

    def get(self, timeout: float | None = None) -> CapturedFrame:
        return self._frames.get(timeout=timeout)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(0.0, timeout))

    def _publish_latest(self, frame: Any) -> None:
        captured = CapturedFrame(
            sequence=self._sequence,
            frame=frame,
            captured_at_utc=datetime.now(UTC),
            captured_at_monotonic=time.monotonic(),
        )
        self._sequence += 1
        try:
            self._frames.put_nowait(captured)
        except queue.Full:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                pass
            with self._state_lock:
                self._dropped_frames += 1
            self._frames.put_nowait(captured)

    def _capture_loop(self) -> None:
        delay = self.config.reconnect_initial_seconds
        capture: CaptureAdapter | None = None
        try:
            while not self._stop.is_set():
                try:
                    is_open = capture is not None and capture.isOpened()
                except Exception:
                    logger.exception("Live video adapter failed while checking its state")
                    is_open = False
                if not is_open:
                    if capture is not None:
                        try:
                            capture.release()
                        except Exception:
                            logger.exception("Could not release failed live video adapter")
                    if self._stop.wait(delay):
                        break
                    try:
                        capture = self.capture_factory(self.source)
                    except Exception:
                        logger.exception("Could not open live video source")
                        capture = None
                    try:
                        is_open = capture is not None and capture.isOpened()
                    except Exception:
                        logger.exception("Live video adapter failed during initialization")
                        is_open = False
                    if not is_open:
                        if capture is not None:
                            try:
                                capture.release()
                            except Exception:
                                logger.exception("Could not release unopened live video adapter")
                        capture = None
                        delay = min(self.config.reconnect_max_seconds, delay * 2)
                        with self._state_lock:
                            self._reconnects += 1
                        continue
                    if self._sequence > 0:
                        with self._state_lock:
                            self._reconnects += 1
                    delay = self.config.reconnect_initial_seconds

                try:
                    ok, frame = capture.read()
                except Exception:
                    logger.exception("Live video adapter raised while reading a frame")
                    ok, frame = False, None
                if not ok or frame is None:
                    try:
                        capture.release()
                    except Exception:
                        logger.exception("Could not release disconnected live video adapter")
                    capture = None
                    delay = min(self.config.reconnect_max_seconds, delay * 2)
                    with self._state_lock:
                        self._reconnects += 1
                    continue
                self._publish_latest(frame)
        finally:
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    logger.exception("Could not release live video adapter during shutdown")
