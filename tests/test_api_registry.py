import pytest
from fastapi.testclient import TestClient

import app.api.main as api


@pytest.fixture(scope="module")
def client(empty_artifacts):
    api._DEPS = None
    with TestClient(api.app) as c:
        yield c
    api._DEPS = None


def test_health_without_a_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and not body["model_loaded"] and body["model_version"] is None


def test_score_without_a_model_answers_503(client):
    sub = {"customer_id": 1, "tenure_months": 6, "plan_annual": 0, "sessions_30d": 3, "days_since_login": 14,
           "price_sensitivity": 0.8, "payment_failures_90d": 0, "support_tickets_90d": 1,
           "monthly_fee": 13.99, "region": "north", "value": 117.5, "offer_cost": 3.8}
    assert client.post("/uplift/score", json={"subscribers": [sub]}).status_code == 503


def test_score_rejects_bad_input(client):
    assert client.post("/uplift/score", json={"subscribers": [{"customer_id": 1}]}).status_code == 422
