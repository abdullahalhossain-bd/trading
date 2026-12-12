import time

from trading_intelligence.video.live_capture import (
    LiveCaptureConfig,
    LiveVideoCapture,
)



class FastCapture:
    def __init__(self, _source):
        self.released = False
        self.counter = 0

    def isOpened(self):
        return not self.released

    def read(self):
        self.counter += 1
        return True, self.counter

    def release(self):
        self.released = True



def test_live_capture_keeps_a_bounded_latest_frame_window():
    created = []

    def factory(source):
        capture = FastCapture(source)
        created.append(capture)
        return capture

    stream = LiveVideoCapture(
        "rtsp://example.invalid/live",
        factory,
        config=LiveCaptureConfig(
            queue_size=2,
            reconnect_initial_seconds=0.01,
            reconnect_max_seconds=0.05,
        ),
    )
    stream.start()
    deadline = time.monotonic() + 1
    while stream.dropped_frames == 0 and time.monotonic() < deadline:
        time.sleep(0.005)

    stream.stop()

    assert stream.dropped_frames > 0
    assert stream._frames.qsize() <= 2
    assert created and created[0].released
    newest = stream.get(timeout=0.1)
    assert newest.sequence > 0
    assert newest.captured_at_utc.tzinfo is not None



def test_live_capture_config_rejects_invalid_queue_size():
    for value in (True, 0, -1, 1.5):
        try:
            LiveCaptureConfig(queue_size=value)
        except ValueError:
            continue
        raise AssertionError(f"queue_size should reject {value!r}")



def test_live_capture_config_rejects_non_finite_or_boolean_delays():
    for field, value in (
        ("reconnect_initial_seconds", True),
        ("reconnect_initial_seconds", float("nan")),
        ("reconnect_initial_seconds", float("inf")),
        ("reconnect_max_seconds", False),
        ("reconnect_max_seconds", float("nan")),
        ("reconnect_max_seconds", float("inf")),
    ):
        try:
            LiveCaptureConfig(**{field: value})
        except ValueError:
            continue
        raise AssertionError(f"{field} should reject {value!r}")



class RaisingCapture(FastCapture):
    def isOpened(self):
        raise RuntimeError("adapter state failure")



def test_live_capture_recovers_when_adapter_state_check_raises():
    created = []

    def factory(source):
        capture = RaisingCapture(source)
        created.append(capture)
        return capture

    stream = LiveVideoCapture(
        "rtsp://example.invalid/live",
        factory,
        config=LiveCaptureConfig(
            queue_size=1,
            reconnect_initial_seconds=0.01,
            reconnect_max_seconds=0.02,
        ),
    )
    stream.start()
    time.sleep(0.05)
    stream.stop()

    assert created
    assert all(capture.released for capture in created)
