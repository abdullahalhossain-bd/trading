from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from trading_intelligence.api.routes import require_zone_reviewer
from trading_intelligence.api.schemas import ZoneEvidenceReviewRequest


def test_zone_reviewer_authentication_fails_closed_when_unconfigured(monkeypatch):
    monkeypatch.setattr(
        "trading_intelligence.api.routes.get_settings",
        lambda: SimpleNamespace(zone_review_api_keys={}),
    )

    with pytest.raises(HTTPException) as exc_info:
        require_zone_reviewer("secret")

    assert exc_info.value.status_code == 503


def test_zone_reviewer_authentication_requires_a_token(monkeypatch):
    monkeypatch.setattr(
        "trading_intelligence.api.routes.get_settings",
        lambda: SimpleNamespace(zone_review_api_keys={"secret": "reviewer-1"}),
    )

    with pytest.raises(HTTPException) as exc_info:
        require_zone_reviewer(None)

    assert exc_info.value.status_code == 401


def test_zone_reviewer_authentication_rejects_unknown_token(monkeypatch):
    monkeypatch.setattr(
        "trading_intelligence.api.routes.get_settings",
        lambda: SimpleNamespace(zone_review_api_keys={"secret": "reviewer-1"}),
    )

    with pytest.raises(HTTPException) as exc_info:
        require_zone_reviewer("wrong-token")

    assert exc_info.value.status_code == 401


def test_zone_reviewer_identity_comes_from_configured_token(monkeypatch):
    monkeypatch.setattr(
        "trading_intelligence.api.routes.get_settings",
        lambda: SimpleNamespace(zone_review_api_keys={"secret": "reviewer-1"}),
    )

    assert require_zone_reviewer("secret") == "reviewer-1"


def test_zone_review_request_does_not_accept_self_asserted_reviewer():
    request = ZoneEvidenceReviewRequest(
        decision="corrected",
        rationale="Corrected the zone boundary from the source chart.",
        correction={"upper_price": 1.25},
    )

    assert "reviewer" not in request.model_dump()
