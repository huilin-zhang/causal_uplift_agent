"""Evaluate · reports 1-4: outcome prediction, effect accuracy, treatment ranking and effect calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import log_loss, roc_auc_score, roc_curve

from app.agents.contracts import RoundSpec
from app.agents.estimate_models import FittedModels, risk_scores
from app.agents.estimate_selection import dr_effects
from app.agents.evaluate_value import column_draws, draw_interval, evaluate_policy, policy_nuisance
from app.causal.metrics import pehe


def _trapezoid(axis: np.ndarray) -> np.ndarray:
    step = np.diff(axis) / 2
    return np.r_[step, 0] + np.r_[0, step]


def _rank_weights(score: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Share of each user inside the top-k set for each k, splitting tie groups evenly (n, len(sizes))."""
    order = np.argsort(-score, kind="stable")
    ordered = score[order]
    group = np.concatenate([[0], np.cumsum(ordered[1:] != ordered[:-1])])
    ends = np.flatnonzero(np.r_[group[1:] != group[:-1], True]) + 1
    starts = np.r_[0, ends[:-1]]
    start, end = np.empty(len(score)), np.empty(len(score))
    start[order], end[order] = starts[group], ends[group]
    return np.clip((sizes[None, :] - start[:, None]) / (end - start)[:, None], 0, 1)


def ranking_contributions(score: np.ndarray, pseudo: np.ndarray, coverage: np.ndarray) -> dict[str, np.ndarray]:
    """Per-user terms whose means are the gain curve, Qini, AUUC and RATE (AUTOC) on the coverage grid.

    Each metric is linear in the DR pseudo-outcomes once the ranking is frozen, so a user bootstrap of
    these terms gives intervals that hold the fitted model fixed. Matches expected_gain_curve on ties.
    """
    # Round so that floating-point noise does not break ties between equal scores.
    inside = _rank_weights(np.round(score, 10), np.round(coverage * len(score)))
    gain = inside * pseudo[:, None]
    # The random reference uses the realized share of users at each grid point, so equal scores give 0.
    realized = np.round(coverage * len(score)) / len(score)
    tail = realized[1:]
    toc = gain[:, 1:] / tail[None, :] - pseudo[:, None]
    weights = _trapezoid(coverage)
    return {"gain": gain, "qini": (gain - realized[None, :] * pseudo[:, None]) @ weights,
            "auuc": gain @ weights, "rate_autoc": toc @ _trapezoid(coverage[1:]), "toc": toc}


def _roc(y: np.ndarray, score: np.ndarray) -> dict:
    fpr, tpr, _ = roc_curve(y, score)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 50).astype(int))
    return {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist()}


def candidate_predictions(models: FittedModels, frame: pd.DataFrame, extra: dict[str, np.ndarray] | None) -> dict:
    baseline = models.predict(frame, "t_learner")[0][:, 0]
    out = {name: models.predict(frame, name) for name in models.available}
    for name, effects in (extra or {}).items():
        mu = np.column_stack([baseline, np.clip(baseline[:, None] + effects, 0, 1)])
        out[name] = (mu, mu - baseline[:, None])
    return out


def model_scorecard(models: FittedModels, test: pd.DataFrame, spec: RoundSpec,
                    truth: np.ndarray | None, outside: np.ndarray, extra: dict[str, np.ndarray] | None = None) -> dict:
    """Evaluator levels 1-4 for every candidate, plus the equal-coverage ranking comparison."""
    benchmark_arm = spec.online.incumbent_action
    nuisance, _ = models.predict(test, "t_learner")
    pseudo = dr_effects(test, nuisance)
    synthetic_effects = truth - truth[:, :1] if truth is not None else None
    coverage = np.linspace(0, 1, 21)
    action = test["action"].to_numpy(int)
    y = test["outcome"].to_numpy()
    candidates = candidate_predictions(models, test, extra)
    candidates["risk"] = (candidates["t_learner"][0], None)
    terms, results = {}, {}
    rng = np.random.default_rng(spec.seed + 23)
    sample = rng.choice(len(test), size=min(800, len(test)), replace=False)
    for name, (mu, effects) in candidates.items():
        score = effects[:, benchmark_arm] if effects is not None else risk_scores(models, test)
        contribution = ranking_contributions(score, pseudo[:, benchmark_arm], coverage)
        terms[name] = contribution
        factual = mu[np.arange(len(test)), action] if effects is not None else 1 - score
        by_arm = {str(arm): {"auc": float(roc_auc_score(y[action == arm], factual[action == arm])),
                             "log_loss": float(log_loss(y[action == arm], factual[action == arm], labels=[0, 1])),
                             "n": int((action == arm).sum())} for arm in range(len(spec.actions))}
        calibration, blp, calibration_test = {}, None, None
        if effects is not None:
            for arm in range(1, len(spec.actions)):
                bins = np.array_split(np.argsort(effects[:, arm], kind="stable"), 5)
                calibration[str(arm)] = [
                    {"n": len(index), "n_arm": int((action[index] == arm).sum()),
                     "n_control": int((action[index] == 0).sum()),
                     "predicted_effect": float(effects[index, arm].mean()),
                     "estimated_effect": float(pseudo[index, arm].mean()),
                     "se": float(pseudo[index, arm].std(ddof=1) / np.sqrt(len(index)))} for index in bins]
            bins = calibration[str(benchmark_arm)]
            # Per-bin check: are the five predicted effects jointly consistent with the measured ones?
            statistic = float(sum(((b["predicted_effect"] - b["estimated_effect"]) / b["se"]) ** 2 for b in bins))
            calibration_test = {"chi_square": statistic, "df": len(bins), "p": float(chi2.sf(statistic, len(bins)))}
            if np.ptp(effects[:, benchmark_arm]) > 1e-9:
                # Best linear predictor: regress DR targets on the score; HC0 standard errors.
                x = np.column_stack([np.ones(len(test)), effects[:, benchmark_arm]])
                beta, *_ = np.linalg.lstsq(x, pseudo[:, benchmark_arm], rcond=None)
                resid = pseudo[:, benchmark_arm] - x @ beta
                bread = np.linalg.inv(x.T @ x)
                cov = bread @ (x.T * resid ** 2) @ x @ bread
                blp = {"intercept": float(beta[0]), "slope": float(beta[1]), "slope_se": float(np.sqrt(cov[1, 1]))}
        synthetic = synthetic_effects is not None and effects is not None
        results[name] = {
            "factual_auc": float(roc_auc_score(y, factual)),
            "factual_log_loss": float(log_loss(y, factual, labels=[0, 1])), "by_arm": by_arm,
            "pehe": pehe(effects[:, 1:], synthetic_effects[:, 1:]) if synthetic else None,
            "pehe_by_arm": {str(arm): pehe(effects[:, arm], synthetic_effects[:, arm])
                            for arm in range(1, len(spec.actions))} if synthetic else None,
            "qini": float(contribution["qini"].mean()), "auuc": float(contribution["auuc"].mean()),
            "rate_autoc": float(contribution["rate_autoc"].mean()),
            "gain_curve": contribution["gain"].mean(axis=0).tolist(),
            "toc_curve": contribution["toc"].mean(axis=0).tolist(),
            "calibration": calibration.get(str(benchmark_arm), []), "calibration_by_arm": calibration, "blp": blp,
            "calibration_test": calibration_test,
            "servable": name in models.available or name == "risk",
            "scatter": {"predicted": effects[sample, benchmark_arm].round(5).tolist(),
                        "true": synthetic_effects[sample, benchmark_arm].round(5).tolist()} if synthetic else None}
    # Paired bootstrap: the same resampled users for every model and metric.
    names = list(terms)
    metrics = ("qini", "auuc", "rate_autoc")
    matrix = np.column_stack([terms[name][metric] for name in names for metric in metrics])
    draws = column_draws(matrix, test["stratum"].to_numpy(), spec.bootstrap_reps, spec.seed + 29)
    for i, name in enumerate(names):
        for j, metric in enumerate(metrics):
            results[name][f"{metric}_ci"] = draw_interval(matrix[:, 3 * i + j].mean(), draws[:, 3 * i + j])
    chosen, risk = 3 * names.index(models.selected), 3 * names.index("risk")
    paired = {"qini_selected_minus_risk": draw_interval(matrix[:, chosen].mean() - matrix[:, risk].mean(),
                                                   draws[:, chosen] - draws[:, risk])}
    rank_actions = {}
    stable = test["user_id"].to_numpy()
    supported = np.flatnonzero(~outside)
    target = min(len(supported), int(np.floor(len(test) * spec.coverage)))
    for name, score in (("uplift", models.predict(test)[1][:, benchmark_arm]), ("risk", risk_scores(models, test))):
        ranking = supported[np.lexsort((stable[supported], -score[supported]))]
        selected = np.zeros(len(test), dtype=int)
        selected[ranking[:target]] = benchmark_arm
        rank_actions[name] = selected
    comparison = evaluate_policy(test, rank_actions["uplift"], rank_actions["risk"], spec, policy_nuisance(models, test))
    comparison["actual_coverage"] = target / len(test)
    if synthetic_effects is not None:
        row = np.arange(len(test))
        uplift, risk_value = (float(synthetic_effects[row, rank_actions[name]].mean()) for name in ("uplift", "risk"))
        comparison["synthetic_expected_increment"] = {"uplift": uplift, "risk": risk_value,
                                                       "relative_gain": (uplift - risk_value) / risk_value
                                                       if risk_value > 0 else None}
    return {"benchmark_action": benchmark_arm, "coverage_axis": coverage.tolist(), "models": results,
            "paired": paired, "selected": models.selected, "test_rows": len(test),
            "roc_selected": {str(arm): _roc(y[action == arm], candidates[models.selected][0][action == arm, arm])
                             for arm in range(len(spec.actions))},
            "equal_coverage_comparison": comparison,
            "pehe_convention": "Root mean squared error of the effect, in probability units"}
