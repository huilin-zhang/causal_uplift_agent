"""Removed from tests/test_api_registry.py when the campaign agent graph was archived.

They exercised /agents, /agent/run and /campaigns/*, which were removed from app/api/main.py.
Kept for reference; they no longer run.
"""

def test_agent_endpoint_and_approval(client):
    out = client.post("/agent/run", json={"question": "Plan this month's retention campaign.", "budget": 100}).json()
    assert out["review"]["passed"] and out["campaign_id"]
    dec = client.post(f"/campaigns/{out['campaign_id']}/decision", json={"reviewer": "test", "approve": True}).json()
    assert dec["status"] == "approved" and dec["contacts_logged"] > 0
    # Approved customers are now in cooldown, so the next campaign must avoid them.
    again = client.post("/agent/run", json={"question": "Plan this month's retention campaign.", "budget": 100}).json()
    assert again["review"]["passed"]



def test_campaign_evaluation_api(client):
    roles = client.get("/agents").json()
    assert len(roles["roles"]) == 8
    out = client.post("/agent/run", json={"question": "Plan a retention campaign", "budget": 20}).json()
    assert out["review"]["passed"] and out["messages"] and out["plan"]
    cid = out["campaign_id"]
    assert client.post(f"/campaigns/{cid}/decision", json={"reviewer": "test", "approve": True}).status_code == 200
    details = client.get(f"/campaigns/{cid}").json()
    outcomes = [{"customer_id": o["customer_id"], "churn_30d": 0} for o in details["snapshot"]["offers"]]
    assert client.post(f"/campaigns/{cid}/evaluate", json={"outcomes": outcomes}).status_code == 422
    result = client.post(f"/campaigns/{cid}/evaluate", json={"outcomes": outcomes, "outcome_window_complete": True})
    assert result.status_code == 200
    assert result.json()["estimate"] == 0 and result.json()["report"]
    assert client.get(f"/campaigns/{cid}").json()["status"] == "evaluated"
