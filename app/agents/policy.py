"""Policy · stage 6: who gets which coupon, under three kinds of policy (fixed coverage, threshold, score).

Every policy is applied to the N users of the first experiment that are not in the long-term holdout. The models
were fit on the train users, so those users are scored by cross-fitted models (each user by a model that did not
see them); validation and test users are scored by the round's models. Observed values (Tab 3) are doubly robust
estimates on the held-out test users only, the one group whose outcomes no model was fit on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app.agents.budget_optimize import allocate, allocation_log
from app.agents.contracts import RoundSpec
from app.agents.estimate_models import FittedModels, fit_models, risk_scores
from app.agents.evaluate_value import ipw, ipw_columns, policy_nuisance, resample_weights
from app.causal.metrics import tie_key

POLICY_MODELS = ("s_learner", "t_learner", "x_learner", "uplift_tree", "causal_forest")
SCORED_MODELS = ("constant", *POLICY_MODELS)   # the budget optimizer adds the Constant effect benchmark
CROSS_FOLDS = 5
COVERAGE_STEPS = 100                            # fixed coverage: steps of 1% of N
SCORE_COVERAGE = (0.0, 0.01, *(round(0.05 * k, 2) for k in range(1, 21)))   # score policy: 0%, 1%, 5%, 10%, … 100%
GUARDRAILS = (  # (key, label, data column, plan limit path or None)
    ("delivery_failure", "Delivery failure", "delivered", "online.max_delivery_failure"),
    ("checkout_error", "Checkout errors", "checkout_error", "online.operating_limits.checkout_error"),
    ("cancel_or_refund", "Cancel or refund", "cancel_or_refund", "online.operating_limits.cancel_or_refund"),
    ("manual_tickets", "Manual support tickets", "manual_tickets", None),
    ("profit", "Average profit per user", "profit", None),
)

# Proposed rule for trusting a model's cut-off (not yet confirmed by the experiment owner). While CONFIRMED is False
# the page shows each model's measured values against the rule and the check stays "Waiting".
CALIBRATION_RULE = {"slope_interval_contains": 1.0, "slope_interval_excludes": 0.0,
                    "error_below": "constant"}
CONFIRMED = False


@dataclass
class Population:
    """The N users a policy is applied to, sorted by user ID, with each model's predictions."""

    frame: pd.DataFrame
    effects: dict[str, np.ndarray]   # model -> (N, actions) predicted effect against no coupon (column 0 is 0)
    gross: np.ndarray                # (N, actions) predicted extra gross value against no coupon, US$
    cost: np.ndarray                 # (N, actions) expected coupon cost, US$
    limits: np.ndarray               # (N, actions) reserved cost: the coupon's face value, US$
    outside: np.ndarray              # (N,) features outside the range seen in training
    test: np.ndarray                 # (N,) held-out test user
    cross_fitted: np.ndarray         # (N,) train user, scored out of fold

    @property
    def users(self) -> np.ndarray:
        return self.frame["user_id"].to_numpy()

    def net(self) -> np.ndarray:
        return self.gross - self.cost


def population(main: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, models: FittedModels,
               spec: RoundSpec, limits_of, outside_of) -> Population:
    """Predictions of every scored model for the N users; train users cross-fitted in CROSS_FOLDS folds."""
    frame = main.sort_values("user_id").reset_index(drop=True)
    users = frame["user_id"].to_numpy()
    limits = limits_of(frame)
    effects = {name: models.predict(frame, name)[1].copy() for name in SCORED_MODELS}
    gross, cost, _ = models.economics(frame, limits)
    train = train.sort_values("user_id").reset_index(drop=True)
    fold = np.random.default_rng(spec.seed + 41).permutation(len(train)) % CROSS_FOLDS
    position = pd.Series(np.arange(len(frame)), index=users)
    for k in range(CROSS_FOLDS):
        fitted = fit_models(train[fold != k].reset_index(drop=True), spec)
        rows = position.loc[train.loc[fold == k, "user_id"]].to_numpy()
        part = frame.iloc[rows]
        # The Constant effect has no per-user fit; fold means would give each fold its own level and rank by fold.
        for name in SCORED_MODELS[1:]:
            effects[name][rows] = fitted.predict(part, name)[1]
        gross[rows], cost[rows], _ = fitted.economics(part, limits[rows])
    in_train = np.isin(users, train["user_id"].to_numpy())
    return Population(frame, effects, gross, cost, limits, outside_of(frame), np.isin(users, test["user_id"].to_numpy()),
                      in_train)


# Tab 1 · Fixed coverage ---------------------------------------------------------------------------

def coverage_order(pop: Population, name: str, arm: int) -> np.ndarray:
    """Users from the highest to the lowest predicted effect of `arm`; ties by user ID."""
    return np.lexsort((pop.users, -tie_key(pop.effects[name][:, arm])))


def fixed_coverage(pop: Population, spec: RoundSpec, names=SCORED_MODELS) -> dict:
    """Best coverage k* per model and coupon arm: the top-k share with the highest predicted total profit."""
    n = len(pop.users)
    edges = np.round(np.arange(COVERAGE_STEPS + 1) * n / COVERAGE_STEPS).astype(int)
    out = {}
    for name in names:
        out[name] = {}
        for arm in range(1, len(spec.actions)):
            order = coverage_order(pop, name, arm)
            benefit = np.r_[0.0, np.cumsum(pop.gross[order, arm])][edges]
            cost = np.r_[0.0, np.cumsum(pop.cost[order, arm])][edges]
            profit = benefit - cost
            best = int(np.argmax(profit))    # the smallest coverage with the highest profit; 0 when none pays
            size = np.diff(edges)
            out[name][str(arm)] = {
                "best_coverage": best / COVERAGE_STEPS, "users": int(edges[best]), "benefit": float(benefit[best]),
                "cost": float(cost[best]), "profit": float(profit[best]),
                "curve": [{"coverage": (j + 1) / COVERAGE_STEPS, "marginal_benefit": float(b), "marginal_cost": float(c)}
                          for j, (b, c) in enumerate(zip(np.diff(benefit) / size, np.diff(cost) / size, strict=True))]}
    return out


def best_cap(fixed: dict, name: str) -> tuple[int, str | None]:
    """A model's coverage cap K for the budget optimizer: its k* for the coupon arm with the highest total profit."""
    arm, best = max(fixed[name].items(), key=lambda item: (item[1]["profit"], -int(item[0])))
    return (best["users"], arm) if best["profit"] > 0 else (0, None)


# Tab 2 · Threshold --------------------------------------------------------------------------------

def effect_spread(pop: Population, spec: RoundSpec) -> dict:
    out = {}
    for name in POLICY_MODELS:
        out[name] = {}
        for arm in range(1, len(spec.actions)):
            values = pop.effects[name][:, arm]
            q1, q2, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            out[name][str(arm)] = {"mean": float(values.mean()), "q1": float(q1), "median": float(q2), "q3": float(q3)}
    return out


def calibration_check(evaluation: dict, spec: RoundSpec) -> dict:
    """The proposed rule for trusting a cut-off, per model and coupon arm, from the stage 5 calibration results."""
    models = evaluation.get("models", {})
    benchmark = models.get(CALIBRATION_RULE["error_below"], {}).get("calibration_error_by_arm", {})
    rows = []
    for name in POLICY_MODELS:
        model = models.get(name, {})
        for arm in range(1, len(spec.actions)):
            blp = (model.get("blp_by_arm") or {}).get(str(arm))
            error = (model.get("calibration_error_by_arm") or {}).get(str(arm))
            base = benchmark.get(str(arm))
            slope = (blp is not None and blp["lower"] <= CALIBRATION_RULE["slope_interval_contains"] <= blp["upper"]
                     and not blp["lower"] <= CALIBRATION_RULE["slope_interval_excludes"] <= blp["upper"])
            below = error is not None and base is not None and error["estimate"] < base["estimate"]
            rows.append({"model": name, "arm": arm, "blp": blp, "error": error, "benchmark_error": base,
                         "slope_ok": bool(slope), "error_ok": bool(below), "passed": bool(slope and below)})
    passed = sum(row["passed"] for row in rows)
    return {"rule": CALIBRATION_RULE, "confirmed": CONFIRMED, "threshold": spec.effect_threshold, "rows": rows,
            "passed": passed, "status": ("Pass" if passed else "Flag") if CONFIRMED else "Waiting"}


# Tab 3 · Score ------------------------------------------------------------------------------------

def net_values(effects: np.ndarray, gross: np.ndarray, cost: np.ndarray, outside: np.ndarray) -> np.ndarray:
    """Value_ik = predicted extra gross value − expected coupon cost; 0 where the predicted effect is not positive,
    for users outside the training support, and for no coupon."""
    values = gross - cost
    values[effects <= 0] = 0.0
    values[outside, :] = 0.0
    values[:, 0] = 0.0
    return values


def best_actions(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each user's action with the highest net value score (no coupon when no coupon scores above 0), and the score."""
    best = values[:, 1:].argmax(axis=1) + 1
    score = values[np.arange(len(values)), best]
    best = np.where(score > 0, best, 0)
    return best, np.where(best > 0, score, 0.0)


def guardrail_surfaces(train: pd.DataFrame, n: int, arms: int) -> dict[str, np.ndarray]:
    """Fixed nuisance surfaces for the guardrail levels: each arm's train mean. With known propensities any fixed
    surface keeps the doubly robust estimate unbiased; the arm means keep its variance low."""
    out = {}
    for key, _, column, _ in GUARDRAILS:
        if key in ("delivery_failure", "profit"):
            continue
        means = train.groupby("group")[column].mean().reindex(range(arms)).fillna(0).to_numpy(float)
        out[column] = np.tile(means, (n, 1))
    return out


def policy_columns(test: pd.DataFrame, actions: np.ndarray, mu: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-user doubly robust terms of one policy on the test users: increments against no coupon for the outcome,
    coupon cost and profit; levels for the guardrails; and the two sums behind the delivery failure rate."""
    columns = {f"inc_{k}": v for k, v in ipw_columns(test, actions, mu).items() if k != "gross_value"}
    for key, _, column, _ in GUARDRAILS:
        if key != "delivery_failure":
            columns[f"level_{key}"] = ipw(test, actions, column, mu)
    # Delivery failure is the share of issued coupons not delivered, read among the users the policy gives one.
    issued = (actions > 0) & (test["action"].to_numpy() == actions)
    weight = issued / test["propensity"].to_numpy()
    columns["fail_num"] = weight * (1 - test["delivered"].astype(float).to_numpy())
    columns["fail_den"] = weight
    return columns


def interval(estimate: float, draws: np.ndarray) -> dict:
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"estimate": float(estimate), "lower": float(lo), "upper": float(hi)}


def ratio(numerator: np.ndarray, denominator: np.ndarray, num_draws: np.ndarray, den_draws: np.ndarray) -> dict | None:
    """A ratio of two means with its bootstrap interval (the ratio recomputed in each draw); None if undefined."""
    if denominator.mean() <= 0 or not (den_draws > 0).all():
        return None
    return interval(numerator.mean() / denominator.mean(), num_draws / den_draws)


def score_curves(pop: Population, test: pd.DataFrame, train: pd.DataFrame, models: FittedModels, spec: RoundSpec,
                 weights: np.ndarray) -> dict:
    """Policy value and guardrails of the score policy at top k, per model, on the held-out test users."""
    rows = np.flatnonzero(pop.test)
    if not np.array_equal(pop.users[rows], test["user_id"].to_numpy()):
        raise ValueError("Test users must be sorted by user ID.")
    n = len(rows)
    mu = {**policy_nuisance(models, test), **guardrail_surfaces(train, n, len(spec.actions))}
    out = {}
    for name in POLICY_MODELS:
        effects = pop.effects[name][rows]
        values = net_values(effects, pop.gross[rows], pop.cost[rows], pop.outside[rows])
        best, score = best_actions(values)
        ranking = np.lexsort((test["user_id"].to_numpy(), -tie_key(score)))
        points, matrices, predicted, treated = [], [], [], []
        for share in SCORE_COVERAGE:
            actions = np.zeros(n, dtype=int)
            top = ranking[:int(round(share * n))]
            actions[top] = best[top]
            columns = policy_columns(test, actions, mu)
            matrices.append(np.column_stack(list(columns.values())))
            predicted.append(float(effects[np.arange(n), actions].mean()))
            treated.append(int((actions > 0).sum()))
        keys = list(columns)
        matrix = np.hstack(matrices)
        draws = weights @ matrix
        width = len(keys)
        for j, share in enumerate(SCORE_COVERAGE):
            block, sample = matrix[:, j * width:(j + 1) * width], draws[:, j * width:(j + 1) * width]

            def stat(key, block=block, sample=sample, keys=keys):
                i = keys.index(key)
                return interval(block[:, i].mean(), sample[:, i])

            outcome, cost, profit = stat("inc_outcome"), stat("inc_cost"), stat("inc_profit")
            clear = outcome["lower"] > 0 or outcome["upper"] < 0
            c, p = keys.index("inc_cost"), keys.index("inc_profit")
            guard = {key: stat(f"level_{key}") for key, *_ in GUARDRAILS if key != "delivery_failure"}
            f, d = keys.index("fail_num"), keys.index("fail_den")
            guard["delivery_failure"] = ratio(block[:, f], block[:, d], sample[:, f], sample[:, d])
            points.append({"coverage": share, "users_with_coupon": treated[j], "predicted": predicted[j],
                           "outcome": outcome, "cost": cost, "profit": profit,
                           "cost_per_outcome": cost["estimate"] / outcome["estimate"] if outcome["estimate"] > 0 else None,
                           "outcome_clear_of_zero": bool(clear),
                           "net_iroi": ratio(block[:, p], block[:, c], sample[:, p], sample[:, c]),
                           "guardrails": guard})
        out[name] = {"actions": {spec.actions[a].name: int((best == a).sum()) for a in range(len(spec.actions))},
                     "points": points}
    limits = {key: spec.setting(path) if path else None for key, _, _, path in GUARDRAILS}
    return {"users": n, "coverage": list(SCORE_COVERAGE), "models": out, "guardrail_limits": limits,
            "harm_margin": spec.online.harm_margin}


# Frozen candidate policy (used by the online test, monitoring and the release scorer) -----------

CANDIDATE_FILE = "candidate_policy.json"


@dataclass(frozen=True)
class CandidatePolicy:
    """The policy the online test runs as its candidate arm and monitoring serves: stage 7's recommendation.

    The coverage cap is frozen as a share (cap_share), not a count, so it applies to a cohort of any size:
    at most floor(cap_share × users) users of a cohort get a coupon, within budget_per_user × users.
    """

    model: str                    # the uplift model whose effect signs decide which coupons are eligible
    strategy: str                 # "top_k" (cap from stage 6) or "full" (no coverage cap)
    cap_share: float              # 1.0 for the full-budget strategy
    budget_per_user: float
    source: str = "Budget optimize"
    selected_on: str = "test users"
    positive_share: dict = field(default_factory=dict)   # share of users with a positive net value: all N, test

    def cap(self, users: int) -> int:
        return int(np.floor(self.cap_share * users + 1e-9))

    def as_dict(self) -> dict:
        return {"model": self.model, "strategy": self.strategy, "cap_share": self.cap_share,
                "budget_per_user": self.budget_per_user, "source": self.source, "selected_on": self.selected_on,
                "positive_share": dict(self.positive_share)}

    @classmethod
    def from_dict(cls, data: dict) -> CandidatePolicy:
        return cls(**{key: data[key] for key in ("model", "strategy", "cap_share", "budget_per_user")},
                   **{key: data[key] for key in ("source", "selected_on", "positive_share") if key in data})


def candidate_from_budget(stage: dict, pop: Population, spec: RoundSpec) -> CandidatePolicy:
    """Freeze stage 7's recommended strategy and model as the candidate policy.

    Raises ValueError when the recommended plan gives no one a coupon: the online test then has no candidate to
    run, and the stage 4 model at the plan's cap is not a fallback.
    """
    strategy = stage["recommended"]
    model = stage["chosen"][strategy]
    plan = stage["models"][model][strategy]
    if plan.get("test_plan", plan)["users_with_coupon"] == 0:
        raise ValueError(f"Stage 7 recommends {strategy} with {model}, which gives no user a coupon; "
                         "there is no candidate policy to test.")
    users = len(pop.users)
    values = net_values(pop.effects[model], pop.gross, pop.cost, pop.outside)
    positive = (values[:, 1:] > 0).any(axis=1)
    return CandidatePolicy(model=model, strategy=strategy, cap_share=1.0 if strategy == "full" else plan["cap"] / users,
                           budget_per_user=spec.budget_per_user,
                           positive_share={"all": float(positive.mean()), "test": float(positive[pop.test].mean())})


def positive_share(models: FittedModels, frame: pd.DataFrame, limits: np.ndarray, outside: np.ndarray,
                   candidate: CandidatePolicy) -> float:
    """Share of a cohort with at least one coupon of positive net value under the candidate (a description)."""
    gross, cost, effects = models.economics(frame, limits, candidate.model)
    return float((net_values(effects, gross, cost, outside)[:, 1:] > 0).any(axis=1).mean()) if len(frame) else 0.0


def policy_arrays(models: FittedModels, frame: pd.DataFrame, limits: np.ndarray, spec: RoundSpec,
                  outside: np.ndarray, *, candidate: CandidatePolicy | None, incumbent: bool = False,
                  log: dict | None = None) -> tuple[np.ndarray, dict]:
    """The frozen policy's action per user: the candidate policy, or with incumbent=True the incumbent.

    The candidate uses its own model's effects and the same net values as stage 7 (net_values), with
    floor(cap_share × users) coupons at most and budget_per_user × users. The incumbent gives the incumbent action
    to the highest risk scores, at most the plan's coverage share. With `log`, also fills log["effects"]
    (predicted effect of each coupon), log["reason"] (why the user got or did not get a coupon) and
    log["priority"] (greedy order).
    """
    if not incumbent and candidate is None:
        raise ValueError("The candidate policy needs a CandidatePolicy (stage 7's recommendation).")
    gross, cost, effects = models.economics(frame, limits, None if incumbent else candidate.model)
    net = gross - cost
    if incumbent:
        budget = spec.budget_per_user * len(frame)
        cap = int(np.floor(spec.coverage * len(frame)))
        values = np.zeros_like(net)
        values[:, spec.online.incumbent_action] = risk_scores(models, frame)
        values[outside, :] = 0
    else:
        budget = candidate.budget_per_user * len(frame)
        cap = candidate.cap(len(frame))
        values = net_values(effects, gross, cost, outside)
    if log is None:
        actions = allocate(values, limits, budget, cap)
    else:
        actions, reason, priority = allocation_log(values, limits, budget, cap)
        reason[outside] = "outside training support"
        log.update(effects=effects, reason=reason, priority=priority)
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


def policy_stage(main: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, models: FittedModels,
                 spec: RoundSpec, evaluation: dict, limits_of, outside_of, holdout: int) -> tuple[dict, Population, np.ndarray]:
    """Stage 6: the three kinds of policy. Returns the stage record, the population and the bootstrap weights."""
    pop = population(main, train, test, models, spec, limits_of, outside_of)
    weights = resample_weights(test["stratum"].to_numpy(), spec.bootstrap_reps, spec.seed + 43)
    stage = {"status": "recorded",
             "population": {"users": len(pop.users), "first_users": spec.first_users, "holdout": holdout,
                            "first_holdout_share": spec.first_holdout_share, "cross_fitted": int(pop.cross_fitted.sum()),
                            "folds": CROSS_FOLDS, "test_users": int(pop.test.sum()),
                            "outside_support": int(pop.outside.sum())},
             "models": list(POLICY_MODELS), "selected": models.selected,
             "fixed_coverage": fixed_coverage(pop, spec),
             "effect_spread": effect_spread(pop, spec),
             "calibration_check": calibration_check(evaluation, spec),
             "score": score_curves(pop, test, train, models, spec, weights)}
    return stage, pop, weights
