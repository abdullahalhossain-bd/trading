import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from trading_intelligence.video import events


class FakeFrame:
    shape = (720, 1280, 3)

    def __init__(self, value: int):
        self.value = value


def install_fake_cv2(monkeypatch) -> None:
    fake_cv2 = SimpleNamespace(
        IMREAD_COLOR=1,
        INTER_AREA=2,
        COLOR_BGR2GRAY=3,
        imread=lambda path, _mode: FakeFrame(
            {
                "frame_000001.jpg": 10,
                "frame_000002.jpg": 10,
                "frame_000003.jpg": 30,
                "frame_000004.jpg": 80,
            }[Path(path).name]
        ),
        resize=lambda frame, _size, interpolation: frame.value,
        cvtColor=lambda value, _conversion: value,
        absdiff=lambda left, right: abs(left - right),
        mean=lambda difference: (float(difference),),
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)


def test_detect_visual_events_filters_duplicates_and_timestamps_candidates(
    monkeypatch, tmp_path
) -> None:
    install_fake_cv2(monkeypatch)
    for index in range(1, 5):
        (tmp_path / f"frame_{index:06d}.jpg").touch()

    result = events.detect_visual_events(
        tmp_path,
        fps=1.0,
        min_event_gap_seconds=0,
    )

    assert result["processed_frame_count"] == 4
    assert result["duplicate_frame_count"] == 1
    assert result["candidate_event_count"] == 2
    assert result["events"][0]["event_type"] == "visual_change_candidate"
    assert result["events"][0]["timestamp_ms"] == 2000
    assert result["events"][1]["event_type"] == "scene_change_candidate"
    assert result["events"][1]["timestamp_ms"] == 3000
    assert result["events"][0]["payload"]["trading_interpretation"] == "unverified"


def test_detect_visual_events_requires_frames(tmp_path, monkeypatch) -> None:
    install_fake_cv2(monkeypatch)
    with pytest.raises(events.EventFrameReadError, match="No extracted frame"):
        events.detect_visual_events(tmp_path, fps=0.2)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"fps": 0}, "fps must be"),
        ({"visual_change_threshold": 1.0}, "Visual-change threshold"),
        ({"scene_change_threshold": 10.0}, "Scene-change threshold"),
    ],
)
def test_detect_visual_events_validates_configuration(tmp_path, kwargs, message) -> None:
    config = {"fps": 0.2}
    config.update(kwargs)
    with pytest.raises(ValueError, match=message):
        events.detect_visual_events(tmp_path, **config)


def test_detect_visual_events_uses_source_pts_when_available(monkeypatch, tmp_path) -> None:
    install_fake_cv2(monkeypatch)
    for index in range(1, 5):
        (tmp_path / f"frame_{index:06d}.jpg").touch()

    result = events.detect_visual_events(
        tmp_path,
        fps=1.0,
        min_event_gap_seconds=0,
        frame_timestamps_ms={2: 1900, 3: 2050, 4: 3100},
    )

    assert result["events"][0]["timestamp_ms"] == 2050
    assert (
        result["events"][0]["payload"]["timestamp_basis"]
        == "source_best_effort_presentation_timestamp"
    )



def test_detect_visual_events_processes_only_requested_chunk_frames(monkeypatch, tmp_path) -> None:
    install_fake_cv2(monkeypatch)
    for index in range(1, 5):
        (tmp_path / f"frame_{index:06d}.jpg").touch()

    result = events.detect_visual_events(
        tmp_path,
        fps=1.0,
        min_event_gap_seconds=0,
        start_frame=3,
        end_frame=4,
    )

    assert result["processed_frame_count"] == 2
    assert result["candidate_event_count"] == 1
    assert result["events"][0]["timestamp_ms"] == 3000
