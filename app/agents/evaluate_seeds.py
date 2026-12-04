"""Evaluate · Tab 5 seed stability: retrain every model with other random seeds and compare the results.

Only the random parts of training change (LightGBM row and feature sampling, the causal forest's tree samples,
the honest tree's sample split). The train/test split, the DR pseudo-outcomes that score the rankings, the
support mask and the coupon limits stay those of the main fit, so a difference between runs comes from
retraining alone. Model selection is not redone: the candidate policy keeps the selected model of the round.
"""

from __future__ import annotations

import time
from itertools import combinations

import numpy as np
import pandas as pd

from app.agents.contracts import RoundSpec
from app.agents.estimate_models import FittedModels, fit_models, risk_scores
from app.agents.estimate_selection import dr_effects
from app.agents.evaluate_scorecard import _rank_weights, ranking_contributions
from app.agents.policy import CandidatePolicy, policy_arrays
from app.causal.metrics import pehe, tie_key

SEED_STEP = 1000  # fit_models adds the arm number to the seed, so nearby seeds would reuse each other's streams
SEEDED = ("s_learner", "t_learner", "x_learner", "uplift_tree", "causal_forest")
# Proposed flags (not yet confirmed by the experiment owner): while CONFIRMED is False the check shows the
# measured values next to these thresholds and its status stays "Waiting".
PROPOSED = {"sd_to_bootstrap_se": 0.5, "policy_overlap": 0.8}
CONFIRMED = False


def seeds(spec: RoundSpec) -> list[int]:
    return [spec.seed + SEED_STEP * k for k in range(spec.seed_runs)]


def overlap(lists: list[np.ndarray]) -> dict:
    """Pairwise overlap of selected-user lists: |A ∩ B| / max(|A|, |B|), and how many users every run picks."""
    sets = [set(map(int, items)) for items in lists]
    matrix = np.eye(len(sets))
    for i, j in combinations(range(len(sets)), 2):
        matrix[i, j] = matrix[j, i] = len(sets[i] & sets[j]) / max(len(sets[i]), len(sets[j]), 1)
    pairs = [matrix[i, j] for i, j in combinations(range(len(sets)), 2)]
    return {"mean_pair": float(np.mean(pairs)) if pairs else None, "min_pair": float(min(pairs)) if pairs else None,
            "in_all": len(set.intersection(*sets)), "in_any": len(set.union(*sets)),
            "sizes": [len(s) for s in sets], "matrix": matrix.round(6).tolist()}


def weighted_overlap(weights: list[np.ndarray], size: int) -> dict:
    """Overlap of top-k lists when tied users at the cut belong to the list in part (weights in [0, 1]).

    Same rule as Qini: a tie group that straddles the cut is shared evenly, so the result does not depend on how
    the ties would be broken. Two runs overlap by sum(w_A * w_B) / k; "in all" and "in any" are expected counts.
    """
    matrix = np.eye(len(weights))
    for i, j in combinations(range(len(weights)), 2):
        matrix[i, j] = matrix[j, i] = float((weights[i] * weights[j]).sum() / size)
    pairs = [matrix[i, j] for i, j in combinations(range(len(weights)), 2)]
    stacked = np.vstack(weights)
    return {"mean_pair": float(np.mean(pairs)) if pairs else None, "min_pair": float(min(pairs)) if pairs else None,
            "in_all": float(stacked.prod(axis=0).sum()), "in_any": float((1 - (1 - stacked).prod(axis=0)).sum()),
            "sizes": [size] * len(weights), "matrix": matrix.round(6).tolist()}


def _summary(values: list[float | None]) -> dict | None:
    if any(v is None for v in values):
        return None
    array = np.asarray(values, float)
    return {"mean": float(array.mean()), "sd": float(array.std(ddof=1)) if len(array) > 1 else None,
            "min": float(array.min()), "max": float(array.max())}


def seed_study(models: FittedModels, train: pd.DataFrame, test: pd.DataFrame, spec: RoundSpec,
               truth: np.ndarray | None, outside: np.ndarray, limits: np.ndarray, evaluation: dict) -> dict:
    started = time.perf_counter()
    arm = spec.online.incumbent_action
    pseudo = dr_effects(test, models.predict(test, "t_learner")[0])[:, arm]
    synthetic = truth - truth[:, :1] if truth is not None else None
    coverage = np.asarray(evaluation["coverage_axis"])
    target = int(np.round(spec.coverage * len(test)))  # the gain-curve point at this coverage
    runs = {name: [] for name in (*SEEDED, "risk")}
    lists = {name: [] for name in runs}
    policies = []
    for k, seed in enumerate(seeds(spec)):
        fitted = models if k == 0 else fit_models(train, spec.model_copy(update={"seed": seed}))
        fitted.selected = models.selected
        for name in runs:
            if name == "risk":
                score, effects = risk_scores(fitted, test), None
            elif name in fitted.available:
                effects = fitted.predict(test, name)[1]
                score = effects[:, arm]
            else:
                continue
            share = _rank_weights(tie_key(score), np.array([target]))[:, 0]  # each user's part of the top list
            lists[name].append(share)
            runs[name].append({
                "seed": seed, "qini": float(ranking_contributions(score, pseudo, coverage)["qini"].mean()),
                "gain_at_coverage": float((share * pseudo).sum() / len(test)),
                "pehe": pehe(effects[:, 1:], synthetic[:, 1:]) if effects is not None and synthetic is not None
                else None})
        # Stage 5 runs before stage 7 picks the candidate, so the seed check keeps the stage 4 model at the plan's cap.
        stage4 = CandidatePolicy(models.selected, "top_k", spec.coverage, spec.budget_per_user, source="Estimate")
        policies.append(policy_arrays(fitted, test, limits, spec, outside, candidate=stage4)[0])
    models_out = {}
    for name, items in runs.items():
        if not items:
            continue
        models_out[name] = {"runs": items, "qini": _summary([r["qini"] for r in items]),
                            "gain_at_coverage": _summary([r["gain_at_coverage"] for r in items]),
                            "pehe": _summary([r["pehe"] for r in items]),
                            "lists": weighted_overlap(lists[name], target)}
    selected_policy = [np.flatnonzero(actions) for actions in policies]
    policy = overlap(selected_policy)
    common = np.array(sorted(set.intersection(*(set(map(int, s)) for s in selected_policy))), dtype=int)
    policy["same_level_share"] = (float(np.mean(np.all([a[common] == policies[0][common] for a in policies], axis=0)))
                                  if len(common) else None)
    chosen = evaluation["models"][models.selected]
    seed_sd = models_out[models.selected]["qini"]["sd"] if models.selected in models_out else None
    ratio = seed_sd / chosen["qini_se"] if seed_sd is not None and chosen["qini_se"] > 0 else None
    flags = {"sd_to_bootstrap_se": ratio is not None and ratio > PROPOSED["sd_to_bootstrap_se"],
             "policy_overlap": policy["mean_pair"] is not None and policy["mean_pair"] < PROPOSED["policy_overlap"]}
    check = {"model": models.selected, "seed_sd": seed_sd, "bootstrap_se": chosen["qini_se"], "ratio": ratio,
             "policy_overlap": policy["mean_pair"], "chance_overlap": target / len(test),
             "thresholds": PROPOSED, "confirmed": CONFIRMED, "flags": flags,
             "status": ("Flag" if any(flags.values()) else "Pass") if CONFIRMED else "Waiting"}
    return {"seeds": seeds(spec), "arm": arm, "coverage": spec.coverage, "list_size": target,
            "models": models_out, "policy": policy, "check": check,
            "seconds": round(time.perf_counter() - started, 1)}
