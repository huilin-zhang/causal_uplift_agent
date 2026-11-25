"""Budget-constrained, one-action-per-user targeting and held-out policy evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.stats import chi2
from sklearn.metrics import log_loss, roc_auc_score, roc_curve

from app.agents.contracts import RoundSpec
from app.agents.models import FittedModels, dr_effects, risk_scores
from app.causal.metrics import pehe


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
    method = "Doubly robust (AIPW, logged propensities)" if mu is not None else "Logged-propensity IPW"
    return {"method": f"{method} with a paired user bootstrap within strata (95%)",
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


def _interval(estimate: float, draws: np.ndarray) -> dict:
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"estimate": float(estimate), "lower": float(lo), "upper": float(hi)}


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
            results[name][f"{metric}_ci"] = _interval(matrix[:, 3 * i + j].mean(), draws[:, 3 * i + j])
    chosen, risk = 3 * names.index(models.selected), 3 * names.index("risk")
    paired = {"qini_selected_minus_risk": _interval(matrix[:, chosen].mean() - matrix[:, risk].mean(),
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


def _ipw_columns(frame: pd.DataFrame, actions: np.ndarray, mu: dict[str, np.ndarray] | None = None) -> dict:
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
        ranking = np.lexsort((stable, -score))
        for share in coverage:
            actions = np.zeros(len(test), dtype=int)
            actions[ranking[:int(round(share * len(test)))]] = arm
            values = _ipw_columns(test, actions, mu)
            columns += [values["outcome"], values["profit"]]
            labels += [(name, share, "outcome"), (name, share, "profit")]
    matrix = np.column_stack(columns)
    draws = column_draws(matrix, test["stratum"].to_numpy(), spec.bootstrap_reps, spec.seed + 31)
    curves = {}
    for i, (name, share, metric) in enumerate(labels):
        curves.setdefault(name, {}).setdefault(metric, []).append(
            {"coverage": float(share), **_interval(matrix[:, i].mean(), draws[:, i])})
    return {"action": arm, "curves": curves, "operating_coverage": spec.coverage,
            "note": "Pointwise 95% intervals. Doubly robust values with logged propensities, per eligible user "
                    "versus no coupon."}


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
    top[np.lexsort((stable, -effects[:, arm]))[:cap]] = arm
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
    matrix = np.column_stack([_ipw_columns(test, actions, mu)[metric] for actions in rules.values() for metric in metrics])
    draws = column_draws(matrix, test["stratum"].to_numpy(), spec.bootstrap_reps, spec.seed + 37)
    out = []
    for r, (name, actions) in enumerate(rules.items()):
        means, sample = matrix[:, 4 * r:4 * r + 4].mean(axis=0), draws[:, 4 * r:4 * r + 4]
        roi = _interval(means[1] / means[2], sample[:, 1] / sample[:, 2]) if (sample[:, 2] > 0).all() else None
        out.append({"rule": name, "coverage": float((actions > 0).mean()),
                    "actions": {spec.actions[a].name: int((actions == a).sum()) for a in range(len(spec.actions))},
                    "incremental_orderers": _interval(means[0], sample[:, 0]),
                    "incremental_profit": _interval(means[1], sample[:, 1]),
                    "incremental_cost": _interval(means[2], sample[:, 2]), "net_iroi": roi,
                    "expected_net": float(net[rows, actions].sum() / n)})
    return {"rules": out, "users": n, "threshold": spec.effect_threshold,
            "predicted_mean_effect": {spec.actions[a].name: float(effects[:, a].mean()) for a in range(1, len(spec.actions))},
            "note": "Doubly robust value per eligible user against no coupon; 95% paired bootstrap. Net iROI = "
                    "incremental profit / incremental coupon cost."}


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
