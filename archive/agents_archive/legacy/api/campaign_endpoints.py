"""Endpoints and request models removed from app/api/main.py and app/api/schemas.py
when the campaign agent graph was archived. Kept for reference; not mounted anywhere.
"""

# ---- from app/api/main.py ----

@app.get("/agents")
def agent_roles() -> dict:
    from app.agents.roles import AGENT_ROLES

    return {"roles": AGENT_ROLES, "automation_level": "assisted", "delivery": "local_simulation"}


@app.post("/agent/run", response_model=AgentResponse)
def agent_run(req: AgentRequest, deps: Deps = Depends(get_deps)) -> AgentResponse:
    state = run_agent(req.question, req.budget, deps.settings, deps,
                      policy_targets=req.policy_targets.model_dump() if req.policy_targets else None)
    return AgentResponse(
        intent=state["intent"], narrative=state["narrative"], review=state.get("review"),
        policy_summary=state.get("policy_summary"), campaign_id=state.get("campaign_id"),
        trace=state["trace"], provider=state["provider"],
        model_version=deps.scorer.version if deps.scorer else None,
        policy_targets=state.get("policy_targets"), plan=state.get("plan"),
        messages=state.get("messages"), opportunities=state.get("opportunities"),
    )


@app.post("/campaigns/{campaign_id}/decision")
def campaign_decision(campaign_id: str, req: ApproveRequest, deps: Deps = Depends(get_deps)) -> dict:
    """Human approval simulates launch with a randomized holdout; no messages are sent."""
    from app.services.campaigns import decide_campaign

    try:
        return decide_campaign(campaign_id, req.approve, req.reviewer, req.exclude_ids, req.note, deps)
    except KeyError as exc:
        raise HTTPException(404, "campaign not found") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/campaigns/{campaign_id}")
def campaign_details(campaign_id: str, deps: Deps = Depends(get_deps)) -> dict:
    from app.services.campaigns import get_campaign

    try:
        return get_campaign(campaign_id, deps)
    except KeyError as exc:
        raise HTTPException(404, "campaign not found") from exc


@app.post("/campaigns/{campaign_id}/evaluate")
def campaign_evaluate(campaign_id: str, req: EvaluationRequest, deps: Deps = Depends(get_deps)) -> dict:
    from app.agents.campaign_evaluation_agent import evaluate_campaign

    if not req.outcome_window_complete:
        raise HTTPException(422, "confirm that the fixed outcome window is complete")
    try:
        return evaluate_campaign(campaign_id, [r.model_dump() for r in req.outcomes], deps)
    except KeyError as exc:
        raise HTTPException(404, "campaign not found") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc

# ---- from app/api/schemas.py ----

class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    budget: int | None = Field(default=None, gt=0, le=50_000)
    policy_targets: PolicyTargets | None = None


class AgentResponse(BaseModel):
    intent: str
    narrative: str
    review: dict[str, Any] | None = None
    policy_summary: dict[str, Any] | None = None
    campaign_id: str | None = None
    trace: list[str]
    provider: str
    model_version: str | None = None
    policy_targets: dict[str, Any] | None = None
    plan: dict[str, Any] | None = None
    messages: list[dict[str, Any]] | None = None
    opportunities: dict[str, Any] | None = None


class ApproveRequest(BaseModel):
    reviewer: str = Field(min_length=1)
    approve: bool
    exclude_ids: list[int] = []
    note: str = ""


class CampaignOutcome(BaseModel):
    customer_id: int
    churn_30d: int = Field(ge=0, le=1, strict=True)


class EvaluationRequest(BaseModel):
    outcomes: list[CampaignOutcome] = Field(min_length=4)
    outcome_window_complete: bool = False
