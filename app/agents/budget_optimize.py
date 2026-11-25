"""Budget optimize · fits the targeting policy to the budget (greedy and exact multiple-choice knapsack)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from app.agents.contracts import RoundSpec
from app.agents.estimate_models import FittedModels


def allocate(values: np.ndarray, limits: np.ndarray, budget: float, cap: int,
             *, method: str = "greedy") -> np.ndarray:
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
                      options={"time_limit": 60, "mip_rel_gap": 1e-4})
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


def budget_report(models: FittedModels, test: pd.DataFrame, limits: np.ndarray, spec: RoundSpec,
                  outside: np.ndarray) -> dict:
    """Stage 7: the user x action value matrix, greedy against exact allocation, and a budget sweep."""
    import time

    gross, cost, effects = models.economics(test, limits)
    net = gross - cost
    values = net.copy()
    values[effects <= 0] = 0.0
    values[outside, :] = 0
    n = len(test)
    rows = np.arange(n)
    budget = spec.budget_per_user * n
    cap = int(np.floor(spec.coverage * n))
    methods, choices = {}, {}
    for method in ("greedy", "milp"):
        started = time.perf_counter()
        try:
            actions = allocate(values, limits, budget, cap, method=method)
        except RuntimeError as exc:
            methods[method] = {"status": str(exc)}
            continue
        choices[method] = actions
        methods[method] = {"status": "ok", "seconds": round(time.perf_counter() - started, 2),
                           "objective": float(values[rows, actions].sum()),
                           "reserved": float(limits[rows, actions].sum()),
                           "expected_cost": float(cost[rows, actions].sum()), "treated": int((actions > 0).sum()),
                           "expected_incremental_orderers": float(effects[rows, actions].sum()),
                           "actions": {spec.actions[a].name: int((actions == a).sum()) for a in range(len(spec.actions))}}
    sample = []
    if "greedy" in choices:
        greedy = choices["greedy"]
        exact = choices.get("milp")
        differ = np.flatnonzero(exact != greedy).tolist()[:2] if exact is not None else []
        picks = list(dict.fromkeys(differ + np.flatnonzero(greedy > 0)[:2].tolist() + np.flatnonzero(greedy == 0)[:1].tolist()))
        for row in picks:
            for a in range(len(spec.actions)):
                sample.append({"user_id": int(test["user_id"].iloc[row]), "action": spec.actions[a].name,
                               "effect": float(effects[row, a]), "reserved_cost": float(limits[row, a]),
                               "expected_cost": float(cost[row, a]), "gross": float(gross[row, a]),
                               "net": float(net[row, a]), "greedy": bool(greedy[row] == a),
                               "exact": bool(exact is not None and exact[row] == a)})
    sweep = []
    for per_user in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        actions = allocate(values, limits, per_user * n, cap)
        sweep.append({"budget_per_user": per_user, "objective_per_user": float(values[rows, actions].sum() / n),
                      "coverage": float((actions > 0).mean()),
                      "reserved_per_user": float(limits[rows, actions].sum() / n)})
    greedy_value, exact_value = methods.get("greedy", {}).get("objective"), methods.get("milp", {}).get("objective")
    return {"users": n, "budget": budget, "cap": cap, "methods": methods, "sample": sample, "sweep": sweep,
            "gap": (exact_value - greedy_value) / exact_value if greedy_value is not None and exact_value else None,
            "value_unit": "Expected net contribution in US$: incremental gross value minus expected coupon cost",
            "constraint": "Reserved cost is the full discount of every coupon issued, so redemptions cannot overspend."}
