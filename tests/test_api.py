"""The API shell: /health and the routes it serves. The /rounds routes are tested in test_rounds.py."""

import pytest
from fastapi.testclient import TestClient

import app.api.main as api


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["provider"]


@pytest.mark.parametrize("method, path", [
    ("get", "/model"), ("post", "/model/reload"), ("get", "/experiment"), ("get", "/benchmark"),
    ("post", "/uplift/score"), ("post", "/policy/recommend"),
])
def test_removed_champion_endpoints_are_gone(client, method, path):
    assert getattr(client, method)(path).status_code == 404
