"""Evaluate · report 5, offline policy value: IPW and doubly robust estimates, bootstrap intervals, value by coverage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.agents.contracts import RoundSpec
from app.agents.estimate_models import FittedModels, risk_scores
from app.causal.metrics import tie_key


def policy_nuisance(models: FittedModels, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Train-fitted predictions of each metric under every action (n x actions), for DR policy values."""
    x = frame[list(models.features)]
    gross = np.column_stack([model.predict(x) for model in models.gross_models])
    cost = np.clip(np.column_stack([np.zeros(len(x))] + [model.predict(x) for model in models.cost_models]), 0, None)
    return {"outcome": models.predict(frame, "t_learner")[0], "gross_value": gross, "cost": cost,
            "profit": gross - cost}


def ipw(frame: pd.DataFrame, actions: np.ndarray, column: str, mu: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Per-user value of following `actions`: IPW, or doubly robust (AIPW) when nuisance predictions are given.

    The DR term mu(x, pi(x)) + 1{A = pi(x)} (Y - mu(x, A)) / P(A) is unbiased for any frozen mu because the
    logged propensities are known, and it has much smaller variance than IPW.
    """
    observed = frame["action"].to_numpy() == actions
    weight = observed / frame["propensity"].to_numpy()
    y = frame[column].to_numpy()
    if mu is None:
        return weight * y
    rows = np.arange(len(frame))
    surface = mu[column]
    return surface[rows, actions] + weight * (y - surface[rows, frame["action"].to_numpy(int)])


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
                    spec: RoundSpec, mu: dict[str, np.ndarray] | None = None) -> dict:
    zero = np.zeros(len(frame), dtype=int)
    y0, yc, yi = (ipw(frame, actions, "outcome", mu) for actions in (zero, candidate, incumbent))
    profit0, profit_candidate, profit_incumbent = (
        ipw(frame, actions, "profit", mu) for actions in (zero, candidate, incumbent)
    )
    columns = {"candidate_increment": yc - y0, "incumbent_increment": yi - y0,
               "outcome_difference": yc - yi, "candidate_profit": profit_candidate - profit0,
               "incumbent_profit": profit_incumbent - profit0,
               "profit_difference": profit_candidate - profit_incumbent,
               "candidate_cost": ipw(frame, candidate, "cost", mu) - ipw(frame, zero, "cost", mu)}
    method = ("Doubly robust: augmented inverse propensity weighting (AIPW) with logged propensities"
              if mu is not None else "Logged-propensity IPW")
    return {"method": f"{method}, and a paired user bootstrap within strata (95%)",
            "users": len(frame), "candidate_action_matches": int((frame["action"].to_numpy() == candidate).sum()),
            "incumbent_action_matches": int((frame["action"].to_numpy() == incumbent).sum()),
            **bootstrap(columns, frame["stratum"].to_numpy(), spec.bootstrap_reps, spec.seed + 19)}


def column_draws(matrix: np.ndarray, strata: np.ndarray, reps: int, seed: int) -> np.ndarray:
    """Stratified user bootstrap of column means: one row of means per replicate."""
    rng = np.random.default_rng(seed)
    draws = np.zeros((reps, matrix.shape[1]))
    for _, indices in pd.Series(np.arange(len(strata))).groupby(strata):
        position = indices.to_numpy()
        for i in range(reps):
            draws[i] += matrix[rng.choice(position, size=len(position), replace=True)].sum(axis=0)
    return draws / len(matrix)


def draw_interval(estimate: float, draws: np.ndarray) -> dict:
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"estimate": float(estimate), "lower": float(lo), "upper": float(hi)}


def ipw_columns(frame: pd.DataFrame, actions: np.ndarray, mu: dict[str, np.ndarray] | None = None) -> dict:
    zero = np.zeros(len(frame), dtype=int)
    return {metric: ipw(frame, actions, metric, mu) - ipw(frame, zero, metric, mu)
            for metric in ("outcome", "profit", "cost", "gross_value")}


def value_by_coverage(models: FittedModels, test: pd.DataFrame, spec: RoundSpec) -> dict:
    """Evaluator level 5: DR value of Top-K targeting with the benchmark coupon by coverage, pointwise CIs."""
    arm = spec.online.incumbent_action
    coverage = np.linspace(0, 1, 11)
    stable = test["user_id"].to_numpy()
    scores = {"Uplift model": models.predict(test)[1][:, arm], "Risk ranking": risk_scores(models, test)}
    mu = policy_nuisance(models, test)
    columns, labels = [], []
    for name, score in scores.items():
        ranking = np.lexsort((stable, -tie_key(score)))
        for share in coverage:
            actions = np.zeros(len(test), dtype=int)
            actions[ranking[:int(round(share * len(test)))]] = arm
            values = ipw_columns(test, actions, mu)
            columns += [values["outcome"], values["profit"]]
            labels += [(name, share, "outcome"), (name, share, "profit")]
    matrix = np.column_stack(columns)
    draws = column_draws(matrix, test["stratum"].to_numpy(), spec.bootstrap_reps, spec.seed + 31)
    curves = {}
    for i, (name, share, metric) in enumerate(labels):
        curves.setdefault(name, {}).setdefault(metric, []).append(
            {"coverage": float(share), **draw_interval(matrix[:, i].mean(), draws[:, i])})
    return {"action": arm, "curves": curves, "operating_coverage": spec.coverage,
            "note": "Pointwise 95% intervals. Doubly robust values with logged propensities, per eligible user "
                    "versus no coupon."}
