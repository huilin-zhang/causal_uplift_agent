"""Policy · turns uplift estimates into a decision rule for who gets which treatment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.agents.budget_optimize import allocate
from app.agents.contracts import RoundSpec
from app.agents.estimate_models import FittedModels, risk_scores
from app.agents.evaluate_value import column_draws, draw_interval, ipw_columns, policy_nuisance
from app.causal.metrics import tie_key


def policy_arrays(models: FittedModels, frame: pd.DataFrame, limits: np.ndarray, spec: RoundSpec,
                  outside: np.ndarray, *, incumbent: bool = False) -> tuple[np.ndarray, dict]:
    gross, cost, effects = models.economics(frame, limits)
    net = gross - cost
    budget = spec.budget_per_user * len(frame)
    cap = int(np.floor(spec.coverage * len(frame)))
    values = net.copy()
    if incumbent:
        values[:] = 0
        values[:, spec.online.incumbent_action] = risk_scores(models, frame)
    else:
        values[effects <= 0] = 0.0
    values[outside, :] = 0
    actions = allocate(values, limits, budget, cap)
    active = np.flatnonzero(actions)
    keys = (active, actions[active])
    spent = float(limits[keys].sum())
    result = {"eligible": len(frame), "coverage": len(active) / len(frame), "cap": cap, "budget": budget,
              "reserved_cost": spent, "budget_utilization": spent / budget,
              "expected_cost": float(cost[keys].sum()), "expected_incremental_gross": float(gross[keys].sum()),
              "expected_net": float(net[keys].sum()), "expected_incremental_outcomes": float(effects[keys].sum()),
              "actions": {str(arm): int(np.sum(actions == arm)) for arm in range(len(spec.actions))},
              "control_due_to_support": int(outside.sum())}
    if spent > budget + 1e-8 or len(active) > cap:
        raise RuntimeError("Allocation violated the frozen resource constraints.")
    return actions, result


def compare_rules(models: FittedModels, test: pd.DataFrame, limits: np.ndarray, spec: RoundSpec,
                  outside: np.ndarray) -> dict:
    """Stage 6: candidate decision rules on the same held-out users, valued against no coupon (DR)."""
    gross, cost, effects = models.economics(test, limits)
    net = gross - cost
    arm = spec.online.incumbent_action
    n = len(test)
    rows = np.arange(n)
    cap = int(np.floor(spec.coverage * n))
    stable = test["user_id"].to_numpy()
    rules = {}
    top = np.zeros(n, dtype=int)
    top[np.lexsort((stable, -tie_key(effects[:, arm])))[:cap]] = arm
    rules[f"Top-K uplift ({spec.actions[arm].name}, top {spec.coverage:.0%})"] = top
    best = effects[:, 1:].argmax(axis=1) + 1
    rules[f"Threshold (best uplift > {spec.effect_threshold * 100:.0f} pp)"] = np.where(
        effects[rows, best] > spec.effect_threshold, best, 0)
    best_net = net[:, 1:].argmax(axis=1) + 1
    positive = (net[rows, best_net] > 0) & (effects[rows, best_net] > 0) & ~outside
    rules["Net-value score (no budget)"] = np.where(positive, best_net, 0)
    rules["Net value + budget (candidate)"], _ = policy_arrays(models, test, limits, spec, outside)
    rules[f"Risk ranking + {spec.actions[spec.online.incumbent_action].name} (incumbent)"], _ = policy_arrays(
        models, test, limits, spec, outside, incumbent=True)
    for uniform in range(1, len(spec.actions)):
        rules[f"Everyone: {spec.actions[uniform].name}"] = np.full(n, uniform)
    metrics = ("outcome", "profit", "cost", "gross_value")
    mu = policy_nuisance(models, test)
    matrix = np.column_stack([ipw_columns(test, actions, mu)[metric] for actions in rules.values() for metric in metrics])
    draws = column_draws(matrix, test["stratum"].to_numpy(), spec.bootstrap_reps, spec.seed + 37)
    out = []
    for r, (name, actions) in enumerate(rules.items()):
        means, sample = matrix[:, 4 * r:4 * r + 4].mean(axis=0), draws[:, 4 * r:4 * r + 4]
        roi = draw_interval(means[1] / means[2], sample[:, 1] / sample[:, 2]) if (sample[:, 2] > 0).all() else None
        out.append({"rule": name, "coverage": float((actions > 0).mean()),
                    "actions": {spec.actions[a].name: int((actions == a).sum()) for a in range(len(spec.actions))},
                    "incremental_orderers": draw_interval(means[0], sample[:, 0]),
                    "incremental_profit": draw_interval(means[1], sample[:, 1]),
                    "incremental_cost": draw_interval(means[2], sample[:, 2]), "net_iroi": roi,
                    "expected_net": float(net[rows, actions].sum() / n)})
    return {"rules": out, "users": n, "threshold": spec.effect_threshold,
            "predicted_mean_effect": {spec.actions[a].name: float(effects[:, a].mean()) for a in range(1, len(spec.actions))},
            "note": "Doubly robust value per eligible user against no coupon; 95% paired bootstrap. Net iROI = "
                    "incremental profit / incremental coupon cost."}
