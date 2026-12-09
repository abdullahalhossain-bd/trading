from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from trading_intelligence.video.chart_pipeline import analyze_chart_image  # noqa: E402


def _chart(path: Path) -> None:
    image = np.full((240, 360, 3), 245, dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (340, 220), (30, 30, 30), 2)
    cv2.line(image, (100, 45), (100, 170), (30, 180, 30), 2)
    cv2.rectangle(image, (94, 90), (106, 140), (30, 180, 30), -1)
    assert cv2.imwrite(str(path), image)


def test_pipeline_uses_explicit_roi_and_persists_review_evidence(tmp_path) -> None:
    image_path = tmp_path / "chart.png"
    evidence_path = tmp_path / "evidence.json"
    _chart(image_path)

    result = analyze_chart_image(
        str(image_path),
        roi={"x": 70, "y": 30, "width": 60, "height": 150},
        evidence_path=str(evidence_path),
        provenance={"video_id": "test-video", "frame_index": 7},
    )

    assert result["status"] == "needs_review"
    assert result["geometry"]["candidate_count"] == 1
    assert result["reconstruction"] is None
    assert evidence_path.is_file()
    assert result["evidence"]["overall_status"] == "needs_review"


def test_pipeline_does_not_auto_select_ambiguous_roi(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "chart.png"
    _chart(image_path)

    monkeypatch.setattr(
        "trading_intelligence.video.chart_pipeline.detect_chart_regions",
        lambda _: {
            "regions": [
                {"x": 10, "y": 10, "width": 100, "height": 100},
                {"x": 120, "y": 10, "width": 100, "height": 100},
            ],
            "status": "needs_review",
        },
    )

    result = analyze_chart_image(str(image_path))

    assert result["status"] == "needs_roi_review"
    assert result["geometry"] is None
