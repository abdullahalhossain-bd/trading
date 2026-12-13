from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from trading_intelligence.video.frame_dedup import compute_dhash, hamming_distance  # noqa: E402


def test_dhash_ignores_webcam_and_banner_changes(tmp_path: Path) -> None:
    base = np.full((300, 400), 245, dtype=np.uint8)
    overlay_changed = base.copy()
    # Webcam region within chart ROI: x=4%-31%, y=55%-88% of crop.
    cv2.rectangle(overlay_changed, (20, 180), (120, 270), 15, -1)
    # Bottom promo and top disclaimer are outside the hashed ROI.
    cv2.rectangle(overlay_changed, (0, 260), (399, 299), 0, -1)
    cv2.rectangle(overlay_changed, (0, 0), (399, 30), 0, -1)
    first, second = tmp_path / "first.png", tmp_path / "second.png"
    assert cv2.imwrite(str(first), base)
    assert cv2.imwrite(str(second), overlay_changed)
    assert compute_dhash(first) == compute_dhash(second)


def test_dhash_changes_when_central_chart_changes(tmp_path: Path) -> None:
    base = np.full((300, 400), 245, dtype=np.uint8)
    changed = base.copy()
    cv2.line(changed, (190, 70), (190, 235), 10, 8)
    first, second = tmp_path / "first.png", tmp_path / "second.png"
    assert cv2.imwrite(str(first), base)
    assert cv2.imwrite(str(second), changed)
    assert hamming_distance(compute_dhash(first), compute_dhash(second)) > 0


def test_dhash_rejects_invalid_roi_parameters(tmp_path: Path) -> None:
    image = np.full((100, 100), 255, dtype=np.uint8)
    path = tmp_path / "frame.png"
    assert cv2.imwrite(str(path), image)
    with pytest.raises(ValueError, match="exclusions"):
        compute_dhash(path, top_exclude=0.7, bottom_exclude=0.2)
