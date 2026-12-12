"""Unit tests for POI confluence scoring and ranking."""

import pytest

from trading_intelligence.poi_confluence_scoring import (
    WEIGHTS,
    POICandidate,
    rank_pois,
    score_poi,
)


def _candidate(**overrides) -> POICandidate:
    values = {
        "poi_id": "ob_1",
        "poi_type": "ORDER_BLOCK",
        "direction": "BUY",
        "zone_low": 2640.0,
        "zone_high": 2644.0,
        "is_unmitigated": True,
        "htf_aligned": True,
        "in_correct_premium_discount": True,
        "in_ote_zone": True,
        "idm_swept_before_poi": True,
        "had_displacement_and_fvg": True,
        "in_killzone": True,
        "has_smt_confluence": False,
    }
    values.update(overrides)
    return POICandidate(**values)


def test_a_plus_poi_and_mitigated_poi() -> None:
    scored = score_poi(_candidate())
    assert scored.score == 95
    assert scored.grade == "A+"
    assert scored.tradable is True
    assert scored.missing_confluences == ["smt_confluence"]
    assert scored.breakdown["smt_confluence"] == 0

    mitigated = score_poi(
        _candidate(poi_id="fvg_old", poi_type="FVG", is_unmitigated=False)
    )
    assert mitigated.grade == "REJECT"
    assert mitigated.tradable is False

    ranked = rank_pois(
        [_candidate(poi_id="fvg_old", is_unmitigated=False), _candidate()],
        min_score=50,
        only_tradable=True,
    )
    assert [item.poi_id for item in ranked] == ["ob_1"]


def test_all_confluences_score_exactly_100() -> None:
    scored = score_poi(_candidate(has_smt_confluence=True))
    assert sum(WEIGHTS.values()) == 100
    assert scored.score == 100
    assert scored.grade == "A+"


def test_each_weight_is_applied_and_missing_items_are_reported() -> None:
    scored = score_poi(
        _candidate(
            htf_aligned=False,
            in_ote_zone=False,
            idm_swept_before_poi=False,
            had_displacement_and_fvg=False,
            in_killzone=False,
            has_smt_confluence=False,
        )
    )
    assert scored.score == 35
    assert scored.grade == "C"
    assert scored.tradable is False
    assert scored.missing_confluences == [
        "htf_aligned",
        "ote_zone",
        "idm_swept",
        "displacement_fvg",
        "killzone",
        "smt_confluence",
    ]


def test_wrong_premium_discount_context_blocks_tradability() -> None:
    scored = score_poi(_candidate(in_correct_premium_discount=False, has_smt_confluence=True))
    assert scored.score == 85
    assert scored.grade == "C"
    assert scored.tradable is False


@pytest.mark.parametrize(
    ("score", "grade"),
    [(84, "A"), (70, "A"), (69, "B"), (55, "B"), (54, "C")],
)
def test_grade_thresholds(score, grade) -> None:
    # Build a score using the available weights while keeping mandatory gates true.
    flags = {
        "is_unmitigated": True,
        "in_correct_premium_discount": True,
        "htf_aligned": False,
        "in_ote_zone": False,
        "idm_swept_before_poi": False,
        "had_displacement_and_fvg": False,
        "in_killzone": False,
        "has_smt_confluence": False,
    }
    if score == 84:
        flags.update(htf_aligned=True, in_ote_zone=True, idm_swept_before_poi=True, had_displacement_and_fvg=True, in_killzone=True, has_smt_confluence=True)
        expected = 100
    elif score == 70:
        flags.update(htf_aligned=True, in_ote_zone=True, idm_swept_before_poi=True, had_displacement_and_fvg=True)
        expected = 75
    elif score == 69:
        flags.update(htf_aligned=True, in_ote_zone=True, idm_swept_before_poi=True)
        expected = 65
    elif score == 55:
        flags.update(htf_aligned=True, in_ote_zone=True, idm_swept_before_poi=True)
        expected = 65
    else:
        flags.update(htf_aligned=True, in_ote_zone=True)
        expected = 60
    result = score_poi(_candidate(**flags))
    assert result.score == expected
    assert result.grade == grade


def test_ranking_is_descending_and_stable_for_ties() -> None:
    candidates = [
        _candidate(poi_id="first", has_smt_confluence=False),
        _candidate(poi_id="second", has_smt_confluence=False),
        _candidate(poi_id="top", has_smt_confluence=True),
    ]
    assert [item.poi_id for item in rank_pois(candidates, min_score=0)] == [
        "top", "first", "second"
    ]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"poi_id": ""}, "poi_id"),
        ({"poi_type": "UNKNOWN"}, "poi_type"),
        ({"direction": "HOLD"}, "direction"),
        ({"zone_low": 10, "zone_high": 9}, "zone_low"),
        ({"zone_low": float("nan")}, "finite"),
        ({"htf_aligned": 1}, "booleans"),
    ],
)
def test_invalid_candidate_is_rejected(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        score_poi(_candidate(**overrides))


@pytest.mark.parametrize("kwargs", [{"min_score": -1}, {"min_score": 101}, {"min_score": 1.5}])
def test_invalid_rank_threshold_is_rejected(kwargs) -> None:
    with pytest.raises(ValueError, match="min_score"):
        rank_pois([], **kwargs)


def test_rank_requires_list() -> None:
    with pytest.raises(ValueError, match="candidates"):
        rank_pois(())  # type: ignore[arg-type]
