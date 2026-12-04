"""Stages 6 and 7: fixed coverage k*, the score policy, the greedy trace and the shared bootstrap weights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.agents.budget_optimize import allocate, greedy_trace
from app.agents.evaluate_value import column_draws, resample_weights
from app.agents.policy import Population, best_actions, best_cap, fixed_coverage, net_values, policy_columns


class _Spec:
    actions = [object(), object()]   # no coupon and one coupon arm


def _population(effect: np.ndarray, gross: np.ndarray, cost: np.ndarray) -> Population:
    n = len(effect)
    zeros = np.zeros(n)
    return Population(frame=pd.DataFrame({"user_id": np.arange(n)}),
                      effects={"m": np.column_stack([zeros, effect])},
                      gross=np.column_stack([zeros, gross]), cost=np.column_stack([zeros, cost]),
                      limits=np.column_stack([zeros, np.ones(n)]), outside=np.zeros(n, bool),
                      test=np.ones(n, bool), cross_fitted=np.zeros(n, bool))


def test_fixed_coverage_stops_where_profit_peaks():
    # 1,000 users ranked by effect; the first 300 bring in 2.0 and cost 1.0, the rest bring in 0.5 and cost 1.0.
    n = 1000
    effect = np.linspace(1, 0, n)
    gross = np.where(np.arange(n) < 300, 2.0, 0.5)
    result = fixed_coverage(_population(effect, gross, np.ones(n)), _Spec(), ("m",))["m"]["1"]
    assert result["best_coverage"] == 0.30 and result["users"] == 300
    assert result["profit"] == pytest.approx(300.0)
    curve = result["curve"]
    assert curve[0]["marginal_benefit"] == pytest.approx(2.0) and curve[-1]["marginal_benefit"] == pytest.approx(0.5)
    assert best_cap({"m": {"1": result}}, "m") == (300, "1")


def test_fixed_coverage_is_zero_when_no_user_pays():
    n = 200
    result = fixed_coverage(_population(np.linspace(1, 0, n), np.full(n, 0.2), np.ones(n)), _Spec(), ("m",))["m"]["1"]
    assert result["best_coverage"] == 0 and result["profit"] == 0
    assert best_cap({"m": {"1": result}}, "m") == (0, None)


def test_score_policy_never_gives_a_coupon_without_positive_effect_or_value():
    effects = np.array([[0, 0.02, -0.01], [0, -0.01, -0.02], [0, 0.01, 0.03], [0, 0.02, 0.02]])
    gross = np.array([[0, 1.0, 5.0], [0, 3.0, 3.0], [0, 0.5, 2.0], [0, 0.1, 0.2]])
    cost = np.array([[0, 0.5, 0.5], [0, 0.5, 0.5], [0, 0.2, 0.5], [0, 0.3, 0.3]])
    outside = np.array([False, False, False, False])
    values = net_values(effects, gross, cost, outside)
    best, score = best_actions(values)
    # User 0: arm 2 has the higher value but a negative effect, so arm 1. User 1: no positive effect. User 3: values < 0.
    assert best.tolist() == [1, 0, 2, 0]
    assert score.tolist() == pytest.approx([0.5, 0.0, 1.5, 0.0])
    outside[2] = True
    assert best_actions(net_values(effects, gross, cost, outside))[0].tolist() == [1, 0, 0, 0]


def test_greedy_trace_gives_the_same_allocation_as_the_optimizer():
    rng = np.random.default_rng(3)
    for cap in (2, 4, 40):
        values = np.column_stack([np.zeros(40), rng.normal(0.2, 0.5, size=(40, 3))])
        limits = np.column_stack([np.zeros(40), rng.uniform(0.5, 3, size=(40, 3))])
        chosen = allocate(values, limits, 15.0, cap)
        steps = greedy_trace(values, limits, 15.0, cap)
        given = {s["user"]: s["action"] for s in steps if s["decision"] == "give"}
        assert given == {int(u): int(chosen[u]) for u in np.flatnonzero(chosen)}
        assert [s["ratio"] for s in steps] == sorted((s["ratio"] for s in steps), reverse=True)
        assert len(given) <= cap and steps[-1]["reserved_so_far"] <= 15.0 + 1e-9


def test_delivery_failure_reads_issued_coupons_only():
    test = pd.DataFrame({"action": [1, 1, 0, 2, 1], "propensity": 0.25,
                         "delivered": [True, False, False, True, True],
                         "outcome": 0.0, "profit": 0.0, "cost": 0.0, "gross_value": 0.0,
                         "checkout_error": 0.0, "cancel_or_refund": 0.0, "manual_tickets": 0.0})
    mu = {c: np.zeros((5, 3)) for c in ("outcome", "profit", "cost", "gross_value", "checkout_error",
                                        "cancel_or_refund", "manual_tickets")}
    columns = policy_columns(test, np.array([1, 1, 1, 0, 0]), mu)
    # The policy gives arm 1 to users 0-2; users 0 and 1 were in arm 1, and one of those two coupons failed.
    assert columns["fail_num"].sum() / columns["fail_den"].sum() == pytest.approx(0.5)


def test_resample_weights_match_the_column_bootstrap():
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(60, 3))
    strata = np.repeat([0, 1, 2], 20)
    weights = resample_weights(strata, 50, 9)
    np.testing.assert_allclose(weights @ matrix, column_draws(matrix, strata, 50, 9), atol=1e-12)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)


def test_report_view_draws_a_label_grid_as_two_pickers():
    from app.agents.report_format import Option
    from app.ui.report_view import _grid

    grid = [Option(f"{a} coupon · {m}", False) for a in ("5%", "15%") for m in ("S-Learner", "T-Learner")]
    assert _grid(grid)
    assert not _grid(grid[:3])
    assert not _grid([Option("Net contribution $/user", True), Option("Extra ordering users", False)])


# Candidate policy = stage 7's recommendation (CHANGES.md "Candidate policy = stage 7 recommendation") -------------

def _stage7(recommended: str, model: str, with_coupon: int = 30, cap: int = 30) -> dict:
    plan = {"users_with_coupon": with_coupon, "cap": cap}
    return {"recommended": recommended, "chosen": {recommended: model},
            "models": {model: {"top_k": plan, "full": {**plan, "cap": 100}}}}


def test_candidate_follows_stage_7_recommendation():
    from types import SimpleNamespace

    from app.agents.policy import candidate_from_budget

    rng = np.random.default_rng(5)
    pop = _population(rng.normal(0.01, 0.02, 100), rng.uniform(0, 2, 100), rng.uniform(0, 1, 100))
    spec = SimpleNamespace(budget_per_user=1.0)
    top = candidate_from_budget(_stage7("top_k", "m"), pop, spec)
    assert (top.model, top.strategy, top.cap_share, top.budget_per_user) == ("m", "top_k", 0.30, 1.0)
    assert top.cap(1000) == 300 and top.cap(7) == 2           # floor(cap_share × users) of any cohort
    assert candidate_from_budget(_stage7("full", "m"), pop, spec).cap_share == 1.0
    with pytest.raises(ValueError):                            # a plan that gives no coupon is not a candidate
        candidate_from_budget(_stage7("top_k", "m", with_coupon=0), pop, spec)
    silent = _stage7("top_k", "m")
    silent["models"]["m"]["top_k"]["test_plan"] = {"users_with_coupon": 0}
    with pytest.raises(ValueError):                            # nor one whose shipped rule gives no test user one
        candidate_from_budget(silent, pop, spec)


class _Models:
    """Two models with opposite effect signs for coupon 1; shared value and cost models."""

    def __init__(self, n: int, seed: int = 9):
        rng = np.random.default_rng(seed)
        effect = rng.normal(0.0, 0.02, size=(n, 2))
        effect[:, 0] = 0
        self.effects = {"a": effect, "b": -effect}
        self.gross = np.column_stack([np.zeros(n), rng.uniform(0, 3, n)])
        self.cost = np.column_stack([np.zeros(n), rng.uniform(0.1, 1, n)])

    def economics(self, frame, limits, name=None):
        return self.gross, self.cost, self.effects[name]


def test_policy_arrays_serve_the_candidate_like_stage_7():
    from types import SimpleNamespace

    from app.agents.policy import CandidatePolicy, policy_arrays

    n = 200
    models = _Models(n)
    frame = pd.DataFrame({"user_id": np.arange(n)})
    limits = np.column_stack([np.zeros(n), np.full(n, 0.9)])
    outside = np.zeros(n, bool)
    outside[:5] = True
    spec = SimpleNamespace(actions=[0, 1], coverage=0.2, budget_per_user=1.0,
                           online=SimpleNamespace(incumbent_action=1))
    for model in ("a", "b"):
        candidate = CandidatePolicy(model=model, strategy="top_k", cap_share=0.15, budget_per_user=0.1)
        actions, plan = policy_arrays(models, frame, limits, spec, outside, candidate=candidate)
        values = net_values(models.effects[model], models.gross, models.cost, outside)
        assert np.array_equal(actions, allocate(values, limits, 0.1 * n, 30))   # the same rule as stage 7
        assert (actions > 0).sum() <= 30 and plan["cap"] == 30
        assert plan["reserved_cost"] <= 0.1 * n + 1e-9
        given = actions > 0
        assert (models.effects[model][given, 1] > 0).all() and not given[outside].any()
    with pytest.raises(ValueError):
        policy_arrays(models, frame, limits, spec, outside, candidate=None)
