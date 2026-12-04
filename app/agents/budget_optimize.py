"""Budget optimize · stage 7: one coupon per user within the budget and a coverage cap (multiple-choice knapsack).

The problem is solved once per model, on the N users of stage 6, for two strategies: A uses the full budget with no
coverage cap (K = N); B caps coverage at the model's own best coverage K from stage 6. Each solution gets the model's
own expected values and the doubly robust values observed on the held-out test users.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from app.agents.contracts import RoundSpec


def allocate(values: np.ndarray, limits: np.ndarray, budget: float, cap: int,
             *, method: str = "greedy", time_limit: float = 60) -> np.ndarray:
    if values.shape != limits.shape or values.ndim != 2 or budget < 0 or not 0 <= cap <= len(values):
        raise ValueError("Invalid value matrix, resource matrix, budget, or coverage cap.")
    if np.isnan(limits).any() or (limits < 0).any() or not np.all(limits[:, 0] == 0):
        raise ValueError("Require nonnegative limits and zero-cost control.")
    choice = np.zeros(len(values), dtype=int)
    user, arm = np.where((values > 0) & np.isfinite(values) & np.isfinite(limits))
    active = arm != 0
    user, arm = user[active], arm[active]
    if not len(user) or cap == 0:
        return choice
    cost, gain = limits[user, arm], values[user, arm]
    if method == "milp":
        n, k = len(values), len(user)
        columns = np.arange(k)
        matrix = coo_matrix((np.r_[np.ones(k * 2), cost],
                             (np.r_[user, np.full(k, n), np.full(k, n + 1)], np.tile(columns, 3))),
                            shape=(n + 2, k)).tocsc()
        result = milp(-gain, integrality=np.ones(k), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(matrix, -np.inf, np.r_[np.ones(n), cap, budget]),
                      options={"time_limit": time_limit, "mip_rel_gap": 1e-4})
        # Status 1 is the time limit: keep the best feasible solution found so far.
        if result.x is None or result.status not in (0, 1):
            raise RuntimeError(f"Budget optimizer failed: {result.message}")
        chosen = result.x > 0.5
        choice[user[chosen]] = arm[chosen]
    elif method == "greedy":
        ratio = np.divide(gain, cost, out=np.full(len(gain), np.inf), where=cost > 0)
        spent, count = 0.0, 0
        for j in np.lexsort((arm, user, -gain, -ratio)):
            if count == cap:
                break
            row, action = user[j], arm[j]
            if choice[row] == 0 and spent + cost[j] <= budget + 1e-9:
                choice[row] = action
                spent += cost[j]
                count += 1
    else:
        raise ValueError(f"Unknown optimizer {method!r}.")
    return choice


ALLOCATION_REASONS = ("allocated", "no positive net value", "coverage cap reached", "budget exceeded")


def allocation_log(values: np.ndarray, limits: np.ndarray, budget: float, cap: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The greedy allocation of allocate(), with why each user got or did not get a coupon.

    Returns (choice, reason, priority). reason is one of ALLOCATION_REASONS; priority is the user's position
    (1 = first) in the greedy order of their best pair, NaN for users with no positive value.
    """
    choice = allocate(values, limits, budget, cap)
    n = len(values)
    reason = np.full(n, "no positive net value", dtype=object)
    priority = np.full(n, np.nan)
    user, arm = np.where((values > 0) & np.isfinite(values) & np.isfinite(limits))
    keep = arm != 0
    user, arm = user[keep], arm[keep]
    if not len(user):
        return choice, reason, priority
    cost, gain = limits[user, arm], values[user, arm]
    ratio = np.divide(gain, cost, out=np.full(len(gain), np.inf), where=cost > 0)
    order = user[np.lexsort((arm, user, -gain, -ratio))]
    first = order[np.sort(np.unique(order, return_index=True)[1])]
    priority[first] = np.arange(1, len(first) + 1)
    # A user with a positive pair but no coupon was stopped by the cap when the cap was full on reaching
    # them, otherwise by the budget.
    chosen = choice > 0
    filled = np.cumsum(chosen[first])
    cap_hit = np.searchsorted(filled, cap) if cap > 0 and filled[-1] >= cap else len(first)
    for position, row in enumerate(first):
        if chosen[row]:
            reason[row] = "allocated"
        else:
            reason[row] = "coverage cap reached" if cap == 0 or position > cap_hit else "budget exceeded"
    return choice, reason, priority


def greedy_trace(values: np.ndarray, limits: np.ndarray, budget: float, cap: int) -> list[dict]:
    """Every user × coupon pair with a positive net value, in the greedy order, with the decision taken on it.

    The same walk as allocate(method="greedy"), written out step by step for a small example.
    """
    user, arm = np.where(values > 0)
    keep = arm != 0
    user, arm = user[keep], arm[keep]
    cost, gain = limits[user, arm], values[user, arm]
    ratio = np.divide(gain, cost, out=np.full(len(gain), np.inf), where=cost > 0)
    chosen = np.zeros(len(values), dtype=int)
    spent, count, steps = 0.0, 0, []
    for j in np.lexsort((arm, user, -gain, -ratio)):
        row, action = int(user[j]), int(arm[j])
        if chosen[row]:
            decision = "has"
        elif count == cap:
            decision = "cap"
        elif spent + cost[j] > budget + 1e-9:
            decision = "budget"
        else:
            decision = "give"
            chosen[row] = action
            spent += cost[j]
            count += 1
        steps.append({"user": row, "action": action, "value": float(gain[j]), "reserved": float(cost[j]),
                      "ratio": float(ratio[j]), "reserved_so_far": float(spent), "decision": decision})
    return steps


def solution(values: np.ndarray, pop, effects: np.ndarray, actions: np.ndarray, budget: float, spec: RoundSpec) -> dict:
    """The model's own expected values for one allocation over the N users."""
    rows = np.arange(len(actions))
    cost = float(pop.cost[rows, actions].sum())
    net = float(values[rows, actions].sum())
    reserved = float(pop.limits[rows, actions].sum())
    return {"users_with_coupon": int((actions > 0).sum()),
            "actions": {spec.actions[a].name: int((actions == a).sum()) for a in range(len(spec.actions))},
            "reserved": reserved, "budget_share": reserved / budget if budget else None, "expected_cost": cost,
            "incremental_gross": float(pop.gross[rows, actions].sum()), "net_value": net,
            "incremental_retention": float(effects[rows, actions].sum() / len(actions)),
            "net_iroi": net / cost if cost > 0 else None}


def observed(test: pd.DataFrame, actions: np.ndarray, mu: dict, weights: np.ndarray, users: int) -> dict:
    """Doubly robust values of one allocation on the held-out test users, per test user, against no coupon."""
    from app.agents.evaluate_value import ipw_columns
    from app.agents.policy import interval, ratio

    columns = ipw_columns(test, actions, mu)
    matrix = np.column_stack([columns["outcome"], columns["profit"], columns["cost"]])
    draws = weights @ matrix
    profit = interval(matrix[:, 1].mean(), draws[:, 1])
    return {"incremental_retention": interval(matrix[:, 0].mean(), draws[:, 0]), "net_value": profit,
            "cost": interval(matrix[:, 2].mean(), draws[:, 2]),
            "total_net_value": {k: v * users for k, v in profit.items()},
            "net_iroi": ratio(matrix[:, 1], matrix[:, 2], draws[:, 1], draws[:, 2])}


SAMPLE_USERS = 6
EXACT_SECONDS = 180


def example(values: np.ndarray, pop, actions: np.ndarray, spec: RoundSpec, cap_share: float, seed: int) -> dict:
    """A worked example from the run: 6 users of the chosen model's matrix, and greedy on them alone.

    Four users who got a coupon in the full-budget solution, one with a positive value who did not, and one with no
    positive value (fewer when a kind is missing; filled from the others), picked at random with the round's seed.
    """
    rng = np.random.default_rng(seed)
    positive = (values[:, 1:] > 0).any(axis=1)
    kinds = [(np.flatnonzero(actions > 0), 4), (np.flatnonzero(positive & (actions == 0)), 1),
             (np.flatnonzero(~positive), 1)]
    picked: list[int] = []
    for pool, size in kinds:
        picked += rng.choice(pool, size=min(size, len(pool)), replace=False).tolist()
    rest = np.setdiff1d(np.arange(len(values)), picked)
    picked += rng.choice(rest, size=SAMPLE_USERS - len(picked), replace=False).tolist()
    picked = np.array(picked)
    sample_values, sample_limits = values[picked], pop.limits[picked]
    chosen = actions[picked]
    with np.errstate(divide="ignore", invalid="ignore"):
        order_key = np.where(chosen > 0, sample_values[np.arange(len(picked)), chosen] /
                             sample_limits[np.arange(len(picked)), chosen], -np.inf)
    order = np.lexsort((pop.users[picked], -order_key))
    picked, sample_values, sample_limits, chosen = picked[order], sample_values[order], sample_limits[order], chosen[order]
    rows = [{"user_id": int(pop.users[i]), "values": sample_values[k].tolist(), "reserved": sample_limits[k].tolist(),
             "chosen": int(chosen[k]), "expected_cost": float(pop.cost[i, chosen[k]])}
            for k, i in enumerate(picked)]
    budget = spec.budget_per_user * SAMPLE_USERS
    cap = max(1, int(round(cap_share * SAMPLE_USERS)))
    scenarios = {}
    for name, limit in (("full", SAMPLE_USERS), ("top_k", cap)):
        given = allocate(sample_values, sample_limits, budget, limit)
        k = np.arange(SAMPLE_USERS)
        cost = float(pop.cost[picked, given].sum())
        net = float(sample_values[k, given].sum())
        reserved = float(sample_limits[k, given].sum())
        scenarios[name] = {"cap": limit, "users": [int(u) for u in np.flatnonzero(given)], "reserved": reserved,
                           "budget_share": reserved / budget, "expected_cost": cost, "net_value": net,
                           "net_iroi": net / cost if cost > 0 else None}
    return {"rows": rows, "budget": budget, "cap": cap, "steps": greedy_trace(sample_values, sample_limits, budget,
                                                                               SAMPLE_USERS),
            "steps_cap": greedy_trace(sample_values, sample_limits, budget, cap), "scenarios": scenarios}


def budget_stage(pop, policy: dict, test: pd.DataFrame, models, spec: RoundSpec, weights: np.ndarray,
                 test_limits: np.ndarray, test_outside: np.ndarray) -> dict:
    """Stage 7: solve the problem once per model and strategy; choose by the observed net value on test users.

    Two views of each plan. The planning view solves over all N users (train users cross-fitted, test users the
    full model): the model's expected values and the coupon mix of the whole population. The test view runs the
    rule as it would ship (CandidatePolicy and policy_arrays: the full model, floor(cap_share × n_test) coupons at
    most, budget_per_user × n_test) on the held-out test users alone; its doubly robust value ("observed") is what
    the choice uses, so the recommended plan's value is the value of the policy that ships.
    """
    import time

    from app.agents.evaluate_value import policy_nuisance
    from app.agents.policy import (
        SCORED_MODELS,
        CandidatePolicy,
        best_cap,
        fixed_coverage,
        net_values,
        policy_arrays,
    )

    n = len(pop.users)
    budget = spec.budget_per_user * n
    mu = policy_nuisance(models, test)
    fixed = {**fixed_coverage(pop, spec, ("constant",)), **policy["fixed_coverage"]}
    results, allocations = {}, {}
    for name in SCORED_MODELS:
        values = net_values(pop.effects[name], pop.gross, pop.cost, pop.outside)
        cap, arm = best_cap(fixed, name)
        results[name] = {"cap_arm": arm}
        for scenario, limit in (("full", n), ("top_k", cap)):
            actions = allocate(values, pop.limits, budget, limit)
            allocations[name, scenario] = (values, actions)
            rule = CandidatePolicy(model=name, strategy=scenario, cap_share=1.0 if scenario == "full" else limit / n,
                                   budget_per_user=spec.budget_per_user)
            shipped, plan = policy_arrays(models, test, test_limits, spec, test_outside, candidate=rule)
            plan = {**plan, "users_with_coupon": int((shipped > 0).sum()),
                    "actions": {spec.actions[a].name: int((shipped == a).sum()) for a in range(len(spec.actions))}}
            results[name][scenario] = {"cap": limit, **solution(values, pop, pop.effects[name], actions, budget, spec),
                                       "test_plan": plan, "observed": observed(test, shipped, mu, weights, n)}

    def winner(scenario: str) -> str:
        # A model whose shipped rule gives no test user a coupon is "no coupon", not a model to choose.
        giving = [m for m in SCORED_MODELS if results[m][scenario]["test_plan"]["users_with_coupon"] > 0]             or list(SCORED_MODELS)
        return max(giving, key=lambda m: results[m][scenario]["observed"]["net_value"]["estimate"])

    chosen = {scenario: winner(scenario) for scenario in ("full", "top_k")}
    a, b = (results[chosen[s]][s]["observed"]["net_value"] for s in ("full", "top_k"))
    overlap = a["lower"] <= b["upper"] and b["lower"] <= a["upper"]
    recommended = "top_k" if overlap or b["estimate"] >= a["estimate"] else "full"
    shown = chosen["top_k"]
    values, actions = allocations[shown, "full"]
    cap = results[shown]["top_k"]["cap"]
    exact = {}
    started = time.perf_counter()
    try:
        # All N users at once: HiGHS took about 55 s on an idle machine, so it gets more than the default 60 s.
        exact_actions = allocate(values, pop.limits, budget, cap, method="milp", time_limit=EXACT_SECONDS)
        rows = np.arange(n)
        greedy_value = results[shown]["top_k"]["net_value"]
        exact_value = float(values[rows, exact_actions].sum())
        exact = {"status": "ok", "net_value": exact_value, "greedy_net_value": greedy_value,
                 "gap": (exact_value - greedy_value) / exact_value if exact_value > 0 else None,
                 "seconds": round(time.perf_counter() - started, 1)}
    except RuntimeError as exc:
        exact = {"status": str(exc)}
    return {"status": "pass", "users": n, "budget_per_user": spec.budget_per_user, "budget": budget,
            "models": results, "chosen": chosen, "recommended": recommended, "intervals_overlap": bool(overlap),
            "shown_model": shown,
            "example": example(values, pop, actions, spec, cap / n if n else 0.0, spec.seed + 47),
            "exact_top_k": exact}
