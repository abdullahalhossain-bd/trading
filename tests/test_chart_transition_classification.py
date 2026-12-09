import pytest

from trading_intelligence.video.events import classify_chart_transition


def test_classifies_small_change_as_minor() -> None:
    assert classify_chart_transition(3.0) == "minor_change"


def test_classifies_large_shift_as_viewport_candidate() -> None:
    assert (
        classify_chart_transition(20.0, shift_x=8.0, shift_y=-1.0, phase_response=0.8)
        == "chart_viewport_shift_candidate"
    )


def test_scene_change_has_priority_over_viewport_shift() -> None:
    assert (
        classify_chart_transition(35.0, shift_x=15.0, shift_y=2.0, phase_response=0.9)
        == "scene_change_candidate"
    )


def test_low_phase_response_does_not_claim_viewport_shift() -> None:
    assert (
        classify_chart_transition(20.0, shift_x=8.0, shift_y=0.0, phase_response=0.01)
        == "visual_change_candidate"
    )


@pytest.mark.parametrize(
    ("change", "shift", "response"),
    [(-1.0, 0.0, 0.0), (100.0, 0.0, 0.0)],
)
def test_classifier_never_uses_unverified_semantics(change, shift, response) -> None:
    result = classify_chart_transition(
        change, shift_x=shift, phase_response=response
    )
    assert result in {
        "minor_change",
        "scene_change_candidate",
        "visual_change_candidate",
        "chart_viewport_shift_candidate",
    }
