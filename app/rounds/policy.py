"""Budget-constrained, one-action-per-user targeting and held-out policy evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from sklearn.metrics import log_loss, roc_auc_score

from app.causal.metrics import expected_gain_curve, pehe
from app.rounds.contracts import RoundSpec
from app.rounds.models import MODEL_NAMES, FittedModels, dr_effects, risk_scores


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
                      constraints=LinearConstraint(matrix, -np.inf, np.r_[np.ones(n), cap, budget]))
        if not result.success:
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


def ipw(frame: pd.DataFrame, actions: np.ndarray, column: str) -> np.ndarray:
    observed = frame["action"].to_numpy() == actions
    return observed * frame[column].to_numpy() / frame["propensity"].to_numpy()


def bootstrap(columns: dict[str, np.ndarray], strata: np.ndarray, reps: int, seed: int) -> dict:
    """Paired user bootstrap within design strata, conditional on frozen held-out policies."""
    matrix = np.column_stack(list(columns.values()))
    rng = np.random.default_rng(seed)
    draws = np.zeros((reps, len(columns)))
    for _, indices in pd.Series(np.arange(len(strata))).groupby(strata):
        position = indices.to_numpy()
        for i in range(reps):
            sample = rng.choice(position, size=len(position), replace=True)
            draws[i] += matrix[sample].sum(axis=0) / len(matrix)
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    result = {name: {"estimate": float(matrix[:, i].mean()), "lower": float(lo[i]), "upper": float(hi[i])}
              for i, name in enumerate(columns)}
    for ratio, numerator, denominator in (("relative_outcome_gain", "outcome_difference", "incumbent_increment"),
                                          ("net_roi", "candidate_profit", "candidate_cost")):
        i, j = list(columns).index(numerator), list(columns).index(denominator)
        if (draws[:, j] > 0).all() and matrix[:, j].mean() > 0:
            bounds = np.quantile(draws[:, i] / draws[:, j], [0.025, 0.975])
            result[ratio] = {"estimate": float(matrix[:, i].mean() / matrix[:, j].mean()),
                             "lower": float(bounds[0]), "upper": float(bounds[1])}
        else:
            result[ratio] = None
    return result


def evaluate_policy(frame: pd.DataFrame, candidate: np.ndarray, incumbent: np.ndarray,
                    spec: RoundSpec) -> dict:
    zero = np.zeros(len(frame), dtype=int)
    y0, yc, yi = (ipw(frame, actions, "outcome") for actions in (zero, candidate, incumbent))
    profit0, profit_candidate, profit_incumbent = (
        ipw(frame, actions, "profit") for actions in (zero, candidate, incumbent)
    )
    columns = {"candidate_increment": yc - y0, "incumbent_increment": yi - y0,
               "outcome_difference": yc - yi, "candidate_profit": profit_candidate - profit0,
               "incumbent_profit": profit_incumbent - profit0,
               "profit_difference": profit_candidate - profit_incumbent,
               "candidate_cost": ipw(frame, candidate, "cost") - ipw(frame, zero, "cost")}
    return {"method": "Logged-propensity IPW with paired stratified bootstrap (95%)",
            "users": len(frame), "candidate_action_matches": int((frame["action"].to_numpy() == candidate).sum()),
            "incumbent_action_matches": int((frame["action"].to_numpy() == incumbent).sum()),
            **bootstrap(columns, frame["stratum"].to_numpy(), spec.bootstrap_reps, spec.seed + 19)}


def model_scorecard(models: FittedModels, test: pd.DataFrame, spec: RoundSpec,
                    truth: np.ndarray | None, outside: np.ndarray) -> dict:
    benchmark_arm = spec.online.incumbent_action
    nuisance, _ = models.predict(test, "t_learner")
    pseudo = dr_effects(test, nuisance)
    synthetic_effects = truth - truth[:, :1] if truth is not None else None
    coverage = np.linspace(0, 1, 21)
    sizes = np.round(coverage * len(test)).astype(int)
    results = {}
    for name in (*MODEL_NAMES, "risk"):
        mu, effects = models.predict(test, name if name != "risk" else "t_learner")
        score = effects[:, benchmark_arm] if name != "risk" else risk_scores(models, test)
        # Use a single frozen treatment in the equal-coverage ranking comparator.
        curve = expected_gain_curve(score, pseudo[:, benchmark_arm])[sizes] / len(test)
        factual = mu[np.arange(len(test)), test["action"].to_numpy(int)] if name != "risk" else 1 - score
        bins = np.array_split(np.argsort(score, kind="stable"), 5)
        calibration = [{"n": len(index), "predicted_effect": float(effects[index, benchmark_arm].mean()),
                        "estimated_effect": float(pseudo[index, benchmark_arm].mean()),
                        "se": float(pseudo[index, benchmark_arm].std(ddof=1) / np.sqrt(len(index)))}
                       for index in bins if len(index) >= 2]
        results[name] = {"factual_auc": float(roc_auc_score(test["outcome"], factual)),
                         "factual_log_loss": float(log_loss(test["outcome"], factual, labels=[0, 1])),
                         "pehe": pehe(effects[:, 1:], synthetic_effects[:, 1:])
                         if synthetic_effects is not None and name != "risk" else None,
                         "qini": float(np.trapezoid(curve - coverage * curve[-1], coverage)),
                         "auuc": float(np.trapezoid(curve, coverage)),
                         "rate_autoc": float(np.trapezoid(curve[1:] / coverage[1:] - curve[-1], coverage[1:])),
                         "gain_curve": curve.tolist(), "calibration": calibration}
    rank_actions = {}
    stable = test["user_id"].to_numpy()
    supported = np.flatnonzero(~outside)
    target = min(len(supported), int(np.floor(len(test) * spec.coverage)))
    for name, score in (("uplift", models.predict(test)[1][:, benchmark_arm]), ("risk", risk_scores(models, test))):
        ranking = supported[np.lexsort((stable[supported], -score[supported]))]
        actions = np.zeros(len(test), dtype=int)
        actions[ranking[:target]] = benchmark_arm
        rank_actions[name] = actions
    comparison = evaluate_policy(test, rank_actions["uplift"], rank_actions["risk"], spec)
    comparison["actual_coverage"] = target / len(test)
    if synthetic_effects is not None:
        row = np.arange(len(test))
        uplift, risk = (float(synthetic_effects[row, rank_actions[name]].mean()) for name in ("uplift", "risk"))
        comparison["synthetic_expected_increment"] = {"uplift": uplift, "risk": risk,
                                                       "relative_gain": (uplift - risk) / risk if risk > 0 else None}
    return {"benchmark_action": benchmark_arm, "coverage_axis": coverage.tolist(), "models": results,
            "equal_coverage_comparison": comparison}
