"""Online test · runs the candidate policy online against the incumbent and a long-term holdout.

The test randomizes users between two policies (Z = 1 candidate, Z = 0 incumbent) and estimates the effect of
operating the policy end to end, Δ = E[Y(π1) − Y(π0)], over all assigned users (intention to treat).

Both policies score every user in the two policy arms before outcomes exist (shadow scoring), so each user carries
the action each policy would choose. Users for whom the two actions are the same get the same treatment in either
arm and contribute no difference. The primary estimate therefore compares the arms on the triggered users (the two
actions differ), adjusts for the pre-period covariate (CUPED), and scales the result back to all assigned users:
Δ = p · Δ_triggered, where p is the triggered share. The plain all-user difference in means is reported as a check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chisquare, norm

from app.agents import online_outcomes
from app.agents.contracts import ExperimentAdapter, RoundSpec
from app.agents.diagnose import audit, support
from app.agents.estimate_models import FittedModels
from app.agents.policy import CandidatePolicy, policy_arrays, positive_share
from app.agents.treatment_assignment import compare, design_power, interval, randomize, stable_uniform

POLICY_NAMES = {"-2": "Exploration", "-1": "Long-term holdout", "0": "Incumbent", "1": "Candidate"}
METRICS = ("outcome", "cost", "profit", "long_outcome")


def run_online(frame: pd.DataFrame, reference: pd.DataFrame, models: FittedModels, adapter: ExperimentAdapter,
               spec: RoundSpec, assigned_time: pd.Timestamp, read_at: pd.Timestamp,
               model_version: str = "", *, candidate: CandidatePolicy) -> tuple:
    _, drift = support(reference, frame, spec.features)
    half = (1 - spec.online.holdout_share - spec.online.exploration_share) / 2
    shares = {-2: spec.online.exploration_share, -1: spec.online.holdout_share, 0: half, 1: half}
    assignments = randomize(frame, shares, spec.seed + 100, assigned_time)
    if spec.online.assignment_field:
        assignments[spec.online.assignment_field] = assignments["group"]
    assignments["action"] = 0
    # Shadow scoring: both policies choose an action for every user in the two policy arms, each within that
    # arm's own budget and coverage cap. The assigned policy's choice is delivered; the other is only logged.
    assignments["candidate_action"] = pd.Series(pd.NA, index=assignments.index, dtype="Int64")
    assignments["incumbent_action"] = pd.Series(pd.NA, index=assignments.index, dtype="Int64")
    allocations = {}
    # Logged at decision time for the two policy arms (plan section 4, uplift scoring and allocation).
    logged = {"model_version": {}, "uplift_score_by_coupon": {}, "uplift_rank": {}, "allocation_reason": {}}
    program = frame.set_index("user_id", drop=False)
    for arm in (0, 1):
        selected = assignments["group"] == arm
        if not selected.any():
            allocations[POLICY_NAMES[str(arm)]] = {"eligible": 0, "reserved_cost": 0.0}
            continue
        cohort = program.loc[assignments.loc[selected, "user_id"]]
        unsupported, _ = support(reference, cohort, spec.features)
        limits = adapter.limits(cohort)
        candidate_log, incumbent_log = {}, {}
        chosen, candidate_plan = policy_arrays(models, cohort, limits, spec, unsupported, candidate=candidate,
                                               log=candidate_log)
        incumbent, incumbent_plan = policy_arrays(models, cohort, limits, spec, unsupported, candidate=None,
                                                  incumbent=True, log=incumbent_log)
        # Described only: the share of the arm with at least one coupon of positive net value (stage 7 records the
        # same share on its N users).
        candidate_plan["positive_share"] = positive_share(models, cohort, limits, unsupported, candidate)
        users = cohort["user_id"].to_numpy()
        effects = candidate_log["effects"][:, 1:]
        own = candidate_log if arm == 1 else incumbent_log
        for i, user in enumerate(users):
            logged["model_version"][user] = model_version
            logged["uplift_score_by_coupon"][user] = [float(v) for v in effects[i]]
            logged["uplift_rank"][user] = candidate_log["priority"][i]
            logged["allocation_reason"][user] = own["reason"][i]
        assignments.loc[selected, "candidate_action"] = chosen
        assignments.loc[selected, "incumbent_action"] = incumbent
        assignments.loc[selected, "action"] = chosen if arm == 1 else incumbent
        allocations[POLICY_NAMES[str(arm)]] = candidate_plan if arm == 1 else incumbent_plan
    for column, values in logged.items():
        assignments[column] = assignments["user_id"].map(values)
    assignments["uplift_rank"] = assignments["uplift_rank"].astype("Int64")
    explore = assignments["group"] == -2
    eligible = np.isfinite(adapter.limits(program.loc[assignments.loc[explore, "user_id"]]))
    weights = eligible * np.array([action.probability for action in spec.actions])
    if len(weights):
        weights /= weights.sum(axis=1, keepdims=True)
        # Hash-based draw per user, so the exploration action is stable and independent of row order.
        u = stable_uniform(assignments.loc[explore, "user_id"], spec.seed + 101)
        action = (u[:, None] > weights.cumsum(axis=1)).sum(axis=1)
        action = np.minimum(action, weights.shape[1] - 1)
        assignments.loc[explore, "action"] = action
        assignments.loc[explore, "exploration_action_probability"] = weights[np.arange(len(weights)), action]
    policy_arms = assignments["group"].isin([0, 1])
    trigger_share = float((assignments.loc[policy_arms, "candidate_action"]
                           != assignments.loc[policy_arms, "incumbent_action"]).mean())
    power = plan_power(reference, spec, int(round(half * len(frame))), trigger_share,
                       triggered_reference(reference, models, adapter, spec, candidate))
    trial = adapter.observe(frame, assignments.copy(), spec.seed + 102)
    audits, joined = audit(frame, assignments, trial, shares, spec, read_at, policy_test=True)
    early_read = assigned_time + pd.Timedelta(hours=spec.primary_hours + spec.label_lag_hours)
    early_audit, early = audit(frame, assignments, trial, shares, spec, early_read, policy_test=True)
    report = read_policy(joined, audits, allocations, spec, drift)
    report["early"] = read_policy(early, early_audit, allocations, spec, drift, early=True)
    report["planned_shares"] = {POLICY_NAMES[str(group)]: share for group, share in shares.items()}
    report["model_version"] = model_version
    report["logged_columns"] = {"online_assignments": list(trial.assignments.columns),
                                "online_delivery": list(trial.deliveries.columns)}
    report.update(online_outcomes.analyze(frame, trial, allocations, spec, assigned_time, read_at, report))
    report["planned_power"] = power
    report["design"] = {
        "unit": "user", "randomization": "Stable hash of user ID with a fixed salt; each user stays in one arm",
        "assigned_time": assigned_time.isoformat(), "early_read": early_read.isoformat(),
        "final_read": read_at.isoformat(), "users": len(frame),
        "budget_per_user": spec.budget_per_user, "coverage_cap": candidate.cap_share,
        "incumbent_coverage_cap": spec.coverage, "candidate_policy": candidate.as_dict(),
        "incumbent_action": spec.actions[spec.online.incumbent_action].name, "covariate": spec.cuped}
    return trial, report


# Power -----------------------------------------------------------------------------------------------------

def triggered_reference(reference: pd.DataFrame, models: FittedModels, adapter: ExperimentAdapter,
                        spec: RoundSpec, candidate: CandidatePolicy) -> np.ndarray:
    """Mask of first-experiment training users for whom the two policies would choose different actions."""
    unsupported, _ = support(reference, reference, spec.features)
    limits = adapter.limits(reference)
    chosen, _ = policy_arrays(models, reference, limits, spec, unsupported, candidate=candidate)
    incumbent, _ = policy_arrays(models, reference, limits, spec, unsupported, candidate=None, incumbent=True)
    return chosen != incumbent


def plan_power(reference: pd.DataFrame, spec: RoundSpec, arm_size: int, trigger_share: float,
               triggered: np.ndarray | None = None, alpha: float = 0.05) -> dict:
    """Power of the primary analysis to detect `online.minimum_lift`, from information known before outcomes.

    A design check run at assignment time. The outcome variance σ² and the CUPED R² come from first-experiment
    training users who would be triggered (`triggered`; all users when it is not given), because the primary
    analysis runs on triggered users. The triggered share p comes from shadow scoring of the test cohort.
    The all-user effect Δ = p · Δ_triggered has Var ≈ 2 p (1 − R²) σ² / n per arm, so the required users per
    arm are n = 2 p (1 − R²) σ² (z_{1−α/2} + z_{power})² / MDE². Only the primary metric is covered; the
    guardrails must also pass, so the chance to advance is somewhat lower.
    """
    mde = spec.online.minimum_lift
    columns = ["outcome", spec.cuped] if spec.cuped else ["outcome"]
    rows = reference[columns] if triggered is None or not triggered.any() else reference.loc[triggered, columns]
    rows = rows.dropna()
    base = float(reference["outcome"].mean())
    r2 = float(rows["outcome"].corr(rows[spec.cuped]) ** 2) if spec.cuped and rows[spec.cuped].std() > 0 else 0.0
    variance = float(rows["outcome"].var(ddof=1))
    z_alpha, z_power = norm.ppf(1 - alpha / 2), norm.ppf(spec.online.power)
    plain = design_power(arm_size, base, mde, alpha)
    out = {"available": mde > 0 and 0 < base < 1 and arm_size > 0, "baseline": base, "minimum_effect": mde,
           "alpha_two_sided": alpha, "target_power": spec.online.power, "per_arm": arm_size,
           "cuped_r2": r2, "trigger_share": trigger_share, "triggered_variance": variance,
           "reference_rows": int(len(rows)),
           "plain_power": plain.get("approximate_power"), "plain_required_per_arm": plain.get("required_per_arm_at_80pct")}
    if not out["available"]:
        return out
    factor = max(trigger_share, 1e-9) * (1 - r2)
    se = np.sqrt(2 * factor * variance / arm_size)
    required = int(np.ceil(2 * factor * variance * (z_alpha + z_power) ** 2 / mde ** 2))
    half = (1 - spec.online.holdout_share - spec.online.exploration_share) / 2
    out.update(approximate_power=float(norm.cdf(mde / se - z_alpha)), planned_se=float(se),
               detectable_at_target=float((z_alpha + z_power) * se), required_per_arm=required,
               required_users=int(np.ceil(required / half)))
    return out


# Readout ---------------------------------------------------------------------------------------------------

def adjusted_difference(rows: pd.DataFrame, metric: str, covariate: str | None, scale: float = 1.0,
                        alpha: float = 0.05) -> dict | None:
    """Candidate minus incumbent mean of `metric`, CUPED-adjusted for `covariate`, times `scale`.

    θ is the pooled within-arm slope of the metric on the covariate; Y_adj = Y − θ (X − X̄). The interval is the
    Welch normal interval of the adjusted difference, scaled by `scale` (the triggered share, treated as fixed).
    """
    if rows[metric].isna().any():
        return None
    a, b = rows[rows["group"].eq(1)], rows[rows["group"].eq(0)]
    if len(a) < 2 or len(b) < 2:
        return None
    y = rows[metric].astype(float)
    theta = 0.0
    if covariate:
        x = rows[covariate].astype(float)
        centered_x = x - x.groupby(rows["group"]).transform("mean")
        centered_y = y - y.groupby(rows["group"]).transform("mean")
        denom = float((centered_x ** 2).sum())
        if denom > 0:
            theta = float((centered_x * centered_y).sum() / denom)
        y = y - theta * (x - x.mean())
    ya, yb = y[rows["group"].eq(1)], y[rows["group"].eq(0)]
    effect = ya.mean() - yb.mean()
    se = np.sqrt(ya.var(ddof=1) / len(ya) + yb.var(ddof=1) / len(yb))
    return {**interval(scale * effect, scale * se, alpha), "n": len(rows), "cuped_theta": theta}


def cuped_adjusted(rows: pd.DataFrame, metric: str, covariate: str | None) -> pd.Series:
    """`metric` minus θ (X − X̄), with θ the pooled within-arm slope (the adjustment of `adjusted_difference`)."""
    y = rows[metric].astype(float)
    if not covariate:
        return y
    x = rows[covariate].astype(float)
    cx = x - x.groupby(rows["group"]).transform("mean")
    cy = y - y.groupby(rows["group"]).transform("mean")
    denom = float((cx ** 2).sum())
    return y - (float((cx * cy).sum()) / denom if denom > 0 else 0.0) * (x - x.mean())


def ratio_interval(rows: pd.DataFrame, numerator: str, denominator: str, z: float = 1.96) -> dict | None:
    """Δnumerator / Δdenominator, such as cost per extra primary outcome, with a delta-method SE and a Fieller
    interval. Fieller stays valid when the denominator is noisy; it has no finite bounds unless the denominator
    difference is significant at the same level."""
    if rows[[numerator, denominator]].isna().any().any():
        return None
    parts = []
    for arm in (1, 0):
        r = rows[rows["group"].eq(arm)]
        if len(r) < 2:
            return None
        n = len(r)
        parts.append((r[numerator].mean(), r[denominator].mean(), r[numerator].var(ddof=1) / n,
                      r[denominator].var(ddof=1) / n, r[[numerator, denominator]].cov().iloc[0, 1] / n))
    (c1, y1, vc1, vy1, cv1), (c0, y0, vc0, vy0, cv0) = parts
    d_num, d_den = c1 - c0, y1 - y0
    if d_den == 0:
        return None
    ratio = d_num / d_den
    v_num, v_den, cov = vc1 + vc0, vy1 + vy0, cv1 + cv0
    var = (v_num - 2 * ratio * cov + ratio ** 2 * v_den) / d_den ** 2
    se = float(np.sqrt(max(var, 0.0)))
    # Fieller: the set of R with (Δnum − R Δden)² ≤ z² Var(Δnum − R Δden).
    a = d_den ** 2 - z ** 2 * v_den
    b = d_num * d_den - z ** 2 * cov
    c = d_num ** 2 - z ** 2 * v_num
    disc = b ** 2 - a * c
    lower = upper = None
    if a > 0 and disc >= 0:
        lower, upper = float((b - np.sqrt(disc)) / a), float((b + np.sqrt(disc)) / a)
    return {"estimate": float(ratio), "se": se, "method": "Fieller", "lower": lower, "upper": upper}


def read_policy(frame: pd.DataFrame, audits: dict, allocations: dict, spec: RoundSpec, drift: dict,
                early: bool = False) -> dict:
    result = {"decision": "investigate", "audit": audits, "resource_caps": allocations, "support": drift}
    if audits["status"] == "investigate":
        return result
    arms = frame[frame["group"].isin([0, 1])]
    triggered = arms[arms["candidate_action"].ne(arms["incumbent_action"])]
    share = len(triggered) / len(arms) if len(arms) else 0.0
    means = {POLICY_NAMES[str(group)]: {"n": len(rows), "triggered": int(rows["candidate_action"].ne(
                 rows["incumbent_action"]).sum()),
              **{m: float(rows[m].mean()) if rows[m].notna().all() else None for m in METRICS}}
             for group, rows in arms.groupby("group", observed=True)}
    enough = triggered["group"].value_counts().reindex([0, 1], fill_value=0).min() >= spec.min_arm_n
    stats = {m: adjusted_difference(triggered, m, spec.cuped, share) if enough else None for m in METRICS}
    result.update(
        arms=means, effects=stats, method="Triggered users, CUPED-adjusted, scaled to all assigned users",
        trigger={"share": share, "users": len(triggered),
                 "by_arm": {POLICY_NAMES[str(g)]: int(n) for g, n in triggered["group"].value_counts().items()},
                 # Keyed "incumbent action → candidate action".
                 "actions": {f"{inc}→{cand}": int(n) for (inc, cand), n in triggered.groupby(
                     ["incumbent_action", "candidate_action"]).size().items()},
                 "effects": {m: adjusted_difference(triggered, m, spec.cuped) if enough else None for m in METRICS}},
        effects_itt={m: compare(arms, 1, m) for m in METRICS},
        versus_holdout=holdout_comparison(frame),
        support_logged_actions=frame[frame["group"].eq(-2)].groupby("action")["action"].size().to_dict())
    serious = []
    if drift["outside_share"] > spec.max_ood:
        serious.append("Population outside training support exceeds threshold.")
    if max(drift["feature_psi"].values()) > spec.max_psi:
        serious.append("Feature PSI exceeds threshold.")
    if any(audits["delivery"][str(arm)]["failure_rate"] > spec.online.max_delivery_failure for arm in (0, 1)):
        serious.append("Delivery failure exceeds threshold.")
    for metric, limit in spec.online.operating_limits.items():
        if any(audits["delivery"][str(arm)].get(metric, 0) > limit for arm in (0, 1)):
            serious.append(f"{metric} exceeds {limit:.1%} of assigned users.")
    for label, arm in (("Incumbent", 0), ("Candidate", 1)):
        rows = arms.loc[arms["group"].eq(arm), "cost"]
        if rows.notna().all() and rows.sum() > allocations[label]["reserved_cost"] + 1e-8:
            serious.append(f"{label} actual cost exceeds reserved resources.")
    if not enough:
        serious.append("Too few triggered users in a policy arm for the primary analysis.")
    else:
        # Shadow scoring must trigger the same share in both arms; a mismatch means broken scoring or logging.
        observed = triggered["group"].value_counts().reindex([0, 1]).to_numpy(float)
        sizes = arms["group"].value_counts().reindex([0, 1]).to_numpy(float)
        p_value = float(chisquare(observed, observed.sum() * sizes / sizes.sum()).pvalue)
        result["trigger"]["srm_p"] = p_value
        if p_value < spec.srm_alpha:
            serious.append("Triggered users are not split like the policy arms (shadow scoring mismatch).")
    result["alerts"] = serious
    if serious:
        return result
    primary, long, profit = (stats[metric] for metric in ("outcome", "long_outcome", "profit"))
    # Cost per extra primary outcome, only when the primary lift is clearly positive (otherwise the ratio is
    # unstable). It uses CUPED-adjusted values of triggered users, like the primary; the triggered share cancels.
    if primary and primary["lower"] > 0:
        adjusted = triggered[["group"]].assign(cost=cuped_adjusted(triggered, "cost", spec.cuped),
                                               outcome=cuped_adjusted(triggered, "outcome", spec.cuped))
        result["cost_per_incremental_outcome"] = ratio_interval(adjusted, "cost", "outcome")
    else:
        result["cost_per_incremental_outcome"] = None
    margins = spec.online
    if ((primary and primary["upper"] < -margins.harm_margin)
        or (long and long["upper"] < -margins.long_margin)
        or (profit and profit["upper"] < -margins.profit_margin)):
        result["decision"] = "revert"
    elif early or not all([primary, long, profit]):
        # The early read can only stop for harm; the advance decision waits for the final read.
        result["decision"] = "wait" if early or audits["pending_primary"] or audits["pending_long"] else "investigate"
    elif primary["lower"] > 0 and long["lower"] >= -margins.long_margin and profit["lower"] >= -margins.profit_margin:
        result["decision"] = "advance"
    else:
        result["decision"] = "hold"
    # A guardrail can lie wholly below zero yet inside its margin. Flag it so the readout states the harm.
    result["guardrail_warnings"] = [m for m in ("long_outcome", "profit") if stats.get(m) and stats[m]["upper"] < 0]
    return result


def mean_difference(a: pd.Series, b: pd.Series, z: float = 1.96) -> dict | None:
    """Welch difference in means with a normal interval (95% by default)."""
    a, b = a.dropna(), b.dropna()
    if len(a) < 2 or len(b) < 2:
        return None
    effect = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {"effect": float(effect), "lower": float(effect - z * se), "upper": float(effect + z * se),
            "n": len(a) + len(b)}


def holdout_comparison(joined: pd.DataFrame) -> dict:
    """Each policy arm against the long-term holdout that received no coupon."""
    holdout = joined[joined["group"].eq(-1)]
    return {POLICY_NAMES[str(arm)]: {metric: mean_difference(joined.loc[joined["group"].eq(arm), metric], holdout[metric])
                                     for metric in ("outcome", "profit", "long_outcome")}
            for arm in (0, 1)}
