"""Evaluate · Tabs 1-4 of stage 5: outcome prediction, effect accuracy, treatment ranking and calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import log_loss, roc_auc_score

from app.agents.contracts import RoundSpec
from app.agents.estimate_models import FittedModels, risk_scores
from app.agents.estimate_selection import dr_effects
from app.agents.evaluate_value import column_draws, draw_interval, evaluate_policy, policy_nuisance
from app.causal.metrics import pehe, tie_key

EVALUATED = ("constant", "s_learner", "t_learner", "x_learner", "uplift_tree", "causal_forest")
OUTCOME_MODELS = ("s_learner", "t_learner")  # the candidates that model the outcome itself (Tab 1)
BINS = 5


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
    inside = _rank_weights(tie_key(score), np.round(coverage * len(score)))
    gain = inside * pseudo[:, None]
    # The random reference uses the realized share of users at each grid point, so equal scores give 0.
    realized = np.round(coverage * len(score)) / len(score)
    tail = realized[1:]
    toc = gain[:, 1:] / tail[None, :] - pseudo[:, None]
    weights = _trapezoid(coverage)
    return {"gain": gain, "qini": (gain - realized[None, :] * pseudo[:, None]) @ weights,
            "auuc": gain @ weights, "rate_autoc": toc @ _trapezoid(coverage[1:]), "toc": toc}


def blp_fit(score: np.ndarray, target: np.ndarray) -> dict | None:
    """Best linear predictor: OLS of the DR targets on the predicted effect, HC0 standard errors, 95% interval."""
    if np.ptp(score) <= 1e-9:
        return None
    x = np.column_stack([np.ones(len(score)), score])
    beta, *_ = np.linalg.lstsq(x, target, rcond=None)
    resid = target - x @ beta
    bread = np.linalg.inv(x.T @ x)
    se = np.sqrt(np.diag(bread @ (x.T * resid ** 2) @ x @ bread))
    return {"intercept": float(beta[0]), "intercept_se": float(se[0]), "slope": float(beta[1]),
            "slope_se": float(se[1]), "lower": float(beta[1] - 1.96 * se[1]), "upper": float(beta[1] + 1.96 * se[1])}


def calibration_bins(effect: np.ndarray) -> list[np.ndarray]:
    """Users sorted by predicted effect in BINS bins of about equal size; a tie group is never split.

    Each tie group goes whole into the bin of its middle user, so a model with few distinct predictions gets
    fewer bins (a constant prediction is one bin). Without ties the bins are the equal split of the sorted users.
    """
    key = tie_key(effect)
    order = np.argsort(key, kind="stable")
    ordered = key[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    ends = np.r_[starts[1:], len(order)]
    position = np.empty(len(order), dtype=int)
    for b, index in enumerate(np.array_split(np.arange(len(order)), BINS)):
        position[index] = b
    label = np.repeat(position[(starts + ends - 1) // 2], ends - starts)
    return [order[label == b] for b in range(BINS) if np.any(label == b)]


def calibration_summary(bins: list[dict]) -> dict:
    """Calibration error (mean |predicted - measured| over bins), its noise floor, and the per-bin chi-square test.

    The measured effect of a bin is noisy, so even exact predictions leave a gap: a bin with standard error SE has
    an expected absolute gap of SE * sqrt(2 / pi). The noise floor is the mean of that over the bins. A bootstrap
    interval is not given: the absolute value biases each draw upward again and has a kink at 0.
    """
    gaps = [b["predicted_effect"] - b["estimated_effect"] for b in bins]
    statistic = float(sum((gap / b["se"]) ** 2 for gap, b in zip(gaps, bins, strict=True)))
    return {"estimate": float(np.mean(np.abs(gaps))),
            "noise_floor": float(np.mean([b["se"] for b in bins]) * np.sqrt(2 / np.pi)), "bins": len(bins),
            "chi_square": statistic, "df": len(bins), "p": float(chi2.sf(statistic, len(bins)))}


def top_list(score: np.ndarray, stable: np.ndarray, supported: np.ndarray, target: int) -> np.ndarray:
    """The `target` supported users with the highest score; the user ID breaks ties."""
    return supported[np.lexsort((stable[supported], -tie_key(score)[supported]))][:target]


def candidate_predictions(models: FittedModels, frame: pd.DataFrame, extra: dict[str, np.ndarray] | None) -> dict:
    baseline = models.predict(frame, "t_learner")[0][:, 0]
    out = {name: models.predict(frame, name) for name in EVALUATED if name in models.available}
    for name, effects in (extra or {}).items():
        mu = np.column_stack([baseline, np.clip(baseline[:, None] + effects, 0, 1)])
        out[name] = (mu, mu - baseline[:, None])
    return out


def _outcome_scores(y: np.ndarray, action: np.ndarray, factual: np.ndarray, arms: int) -> dict:
    """ROC AUC and LogLoss on the test users of each arm."""
    return {str(arm): {"auc": float(roc_auc_score(y[action == arm], factual[action == arm])),
                       "log_loss": float(log_loss(y[action == arm], factual[action == arm], labels=[0, 1])),
                       "n": int((action == arm).sum())} for arm in range(arms)}


def model_scorecard(models: FittedModels, test: pd.DataFrame, spec: RoundSpec,
                    truth: np.ndarray | None, outside: np.ndarray, extra: dict[str, np.ndarray] | None = None) -> dict:
    """Evaluator levels 1-4 for every candidate and coupon arm, plus the equal-coverage ranking comparison.

    Every interval comes from one paired, stratified user bootstrap of per-user terms, so models, arms and
    metrics are compared on the same resampled users while the fitted models stay fixed.
    """
    benchmark_arm = spec.online.incumbent_action
    arms = range(1, len(spec.actions))
    nuisance, _ = models.predict(test, "t_learner")
    pseudo = dr_effects(test, nuisance)
    synthetic_effects = truth - truth[:, :1] if truth is not None else None
    coverage = np.linspace(0, 1, 21)
    action = test["action"].to_numpy(int)
    y = test["outcome"].to_numpy()
    rows = np.arange(len(test))
    candidates = candidate_predictions(models, test, extra)
    candidates["risk"] = (candidates["t_learner"][0], None)
    columns, slots, results = [], {}, {}

    def add(key, values: np.ndarray) -> None:
        values = values.reshape(len(test), -1)
        start = sum(c.shape[1] for c in columns)
        slots[key] = slice(start, start + values.shape[1])
        columns.append(values)

    for name, (mu, effects) in candidates.items():
        own = models.outcome(test, name) if name in OUTCOME_MODELS else None
        # S- and T-Learner: the model's own outcome prediction. The others model only the effect, so their factual
        # score (read by MLflow and report.md, not by the stage page) stays the control model plus the effect.
        if own is not None:
            factual = own[rows, action]
        else:
            factual = mu[rows, action] if effects is not None else 1 - risk_scores(models, test)
        result = {"factual_auc": float(roc_auc_score(y, factual)),
                  "factual_log_loss": float(log_loss(y, factual, labels=[0, 1])),
                  "own_outcome": _outcome_scores(y, action, factual, len(spec.actions)) if own is not None else None,
                  "servable": name in models.available or name == "risk"}
        score = effects[:, benchmark_arm] if effects is not None else risk_scores(models, test)
        contribution = ranking_contributions(score, pseudo[:, benchmark_arm], coverage)
        for metric in ("qini", "auuc", "rate_autoc"):
            add((name, metric), contribution[metric])
            result[metric] = float(contribution[metric].mean())
        result["gain_curve"] = contribution["gain"].mean(axis=0).tolist()
        if effects is not None:
            synthetic = synthetic_effects is not None
            result.update({
                "pehe": pehe(effects[:, 1:], synthetic_effects[:, 1:]) if synthetic else None,
                "pehe_by_arm": {str(arm): pehe(effects[:, arm], synthetic_effects[:, arm]) for arm in arms}
                if synthetic else None,
                "gain_curve_by_arm": {}, "blp_by_arm": {}, "calibration_by_arm": {}, "calibration_error_by_arm": {}})
            for arm in arms:
                per_arm = (contribution if arm == benchmark_arm
                           else ranking_contributions(effects[:, arm], pseudo[:, arm], coverage))
                add((name, "qini", arm), per_arm["qini"])
                result["gain_curve_by_arm"][str(arm)] = per_arm["gain"].mean(axis=0).tolist()
                result["blp_by_arm"][str(arm)] = blp_fit(effects[:, arm], pseudo[:, arm])
                bins = calibration_bins(effects[:, arm])
                result["calibration_by_arm"][str(arm)] = [
                    {"n": len(index), "n_arm": int((action[index] == arm).sum()),
                     "n_control": int((action[index] == 0).sum()),
                     "predicted_effect": float(effects[index, arm].mean()),
                     "estimated_effect": float(pseudo[index, arm].mean()),
                     "se": float(pseudo[index, arm].std(ddof=1) / np.sqrt(len(index)))} for index in bins]
                result["calibration_error_by_arm"][str(arm)] = calibration_summary(result["calibration_by_arm"][str(arm)])
            # Per-bin check: are the predicted effects jointly consistent with the measured ones?
            summary = result["calibration_error_by_arm"][str(benchmark_arm)]
            result.update({"calibration": result["calibration_by_arm"][str(benchmark_arm)],
                           "blp": result["blp_by_arm"][str(benchmark_arm)],
                           "calibration_test": {key: summary[key] for key in ("chi_square", "df", "p")}})
        else:  # risk ranking: a score, not an effect, so it has no effect accuracy or calibration
            result.update({"pehe": None, "pehe_by_arm": None, "calibration": [], "calibration_by_arm": {},
                           "blp": None, "calibration_test": None})
        results[name] = result
    # Paired bootstrap: the same resampled users for every model, arm and metric.
    matrix = np.hstack(columns)
    draws = column_draws(matrix, test["stratum"].to_numpy(), spec.bootstrap_reps, spec.seed + 29)
    means = np.array([matrix[:, j].mean() for j in range(matrix.shape[1])])  # one column at a time: same sums as before

    def first(key, source: np.ndarray):
        return source[..., slots[key]][..., 0]

    risk_qini = first(("risk", "qini"), draws)
    for name, result in results.items():
        for metric in ("qini", "auuc", "rate_autoc"):
            result[f"{metric}_ci"] = draw_interval(first((name, metric), means), first((name, metric), draws))
        qini_draws = first((name, "qini"), draws)
        result["qini_se"] = float(qini_draws.std(ddof=1))
        if name != "risk":
            result["qini_minus_risk"] = draw_interval(result["qini"] - results["risk"]["qini"], qini_draws - risk_qini)
        if (name, "qini", benchmark_arm) in slots:
            result["qini_by_arm"] = {str(arm): draw_interval(first((name, "qini", arm), means),
                                                             first((name, "qini", arm), draws)) for arm in arms}
    paired = {"qini_selected_minus_risk": results[models.selected]["qini_minus_risk"]}
    rank_actions = {}
    stable = test["user_id"].to_numpy()
    supported = np.flatnonzero(~outside)
    target = min(len(supported), int(np.floor(len(test) * spec.coverage)))
    for name, score in (("uplift", models.predict(test)[1][:, benchmark_arm]), ("risk", risk_scores(models, test))):
        selected = np.zeros(len(test), dtype=int)
        selected[top_list(score, stable, supported, target)] = benchmark_arm
        rank_actions[name] = selected
    comparison = evaluate_policy(test, rank_actions["uplift"], rank_actions["risk"], spec, policy_nuisance(models, test))
    comparison["actual_coverage"] = target / len(test)
    if synthetic_effects is not None:
        uplift, risk_value = (float(synthetic_effects[rows, rank_actions[name]].mean()) for name in ("uplift", "risk"))
        comparison["synthetic_expected_increment"] = {"uplift": uplift, "risk": risk_value,
                                                       "relative_gain": (uplift - risk_value) / risk_value
                                                       if risk_value > 0 else None}
    return {"benchmark_action": benchmark_arm, "coverage_axis": coverage.tolist(), "models": results,
            "paired": paired, "selected": models.selected, "test_rows": len(test), "calibration_bins": BINS,
            "equal_coverage_comparison": comparison,
            "pehe_convention": "Root mean squared error of the effect, in probability units"}
