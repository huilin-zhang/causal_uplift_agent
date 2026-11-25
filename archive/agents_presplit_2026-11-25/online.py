"""Independent policy assignment, maturity gates, and monitoring evidence."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.agents.contracts import ExperimentAdapter, RoundSpec
from app.agents.models import FittedModels
from app.agents.policy import policy_arrays
from app.agents.trial import audit, compare, design_power, randomize, support

POLICY_NAMES = {"-2": "Exploration", "-1": "Long-term holdout", "0": "Incumbent", "1": "Candidate"}


def run_online(frame: pd.DataFrame, reference: pd.DataFrame, models: FittedModels, adapter: ExperimentAdapter,
               spec: RoundSpec, assigned_at: pd.Timestamp, read_at: pd.Timestamp) -> tuple:
    _, drift = support(reference, frame, spec.features)
    half = (1 - spec.online.holdout_share - spec.online.exploration_share) / 2
    shares = {-2: spec.online.exploration_share, -1: spec.online.holdout_share, 0: half, 1: half}
    assignments = randomize(frame, shares, spec.seed + 100, assigned_at)
    assignments["action"] = 0
    allocations = {}
    program = frame.set_index("user_id", drop=False)
    for arm in (0, 1):
        selected = assignments["group"] == arm
        if not selected.any():
            allocations[POLICY_NAMES[str(arm)]] = {"eligible": 0, "reserved_cost": 0.0}
            continue
        cohort = program.loc[assignments.loc[selected, "user_id"]]
        unsupported, _ = support(reference, cohort, spec.features)
        choices, plan = policy_arrays(models, cohort, adapter.limits(cohort), spec, unsupported, incumbent=arm == 0)
        assignments.loc[selected, "action"] = choices
        allocations[POLICY_NAMES[str(arm)]] = plan
    explore = assignments["group"] == -2
    eligible = np.isfinite(adapter.limits(program.loc[assignments.loc[explore, "user_id"]]))
    rng = np.random.default_rng(spec.seed + 101)
    weights = eligible * np.array([action.probability for action in spec.actions])
    if len(weights):
        weights /= weights.sum(axis=1, keepdims=True)
        action = (rng.random(len(weights))[:, None] > weights.cumsum(axis=1)).sum(axis=1)
        action = np.minimum(action, weights.shape[1] - 1)
        assignments.loc[explore, "action"] = action
        assignments.loc[explore, "exploration_action_probability"] = weights[np.arange(len(weights)), action]
    trial = adapter.observe(frame, assignments.copy(), spec.seed + 102)
    audits, joined = audit(frame, assignments, trial, shares, spec, read_at, policy_test=True)
    early_audit, early = audit(frame, assignments, trial, shares, spec, assigned_at + pd.Timedelta(
        hours=spec.primary_hours + spec.label_lag_hours), policy_test=True)
    report = read_policy(joined, audits, allocations, spec, drift)
    report["early"] = read_policy(early, early_audit, allocations, spec, drift)
    report["planned_shares"] = {POLICY_NAMES[str(group)]: share for group, share in shares.items()}
    report["planned_power"] = design_power(int(half * len(frame)), spec.planning_baseline,
                                            spec.online.minimum_lift, 0.05)
    return trial, report


def read_policy(frame: pd.DataFrame, audits: dict, allocations: dict, spec: RoundSpec, drift: dict) -> dict:
    result = {"decision": "investigate", "audit": audits, "resource_caps": allocations, "support": drift}
    if audits["status"] == "investigate":
        return result
    arms = frame[frame["group"].isin([0, 1])]
    metrics = ["outcome", "cost", "profit", "long_outcome"]
    means = {POLICY_NAMES[str(group)]: {"n": len(rows),
              **{m: float(rows[m].mean()) if rows[m].notna().all() else None for m in metrics}}
             for group, rows in arms.groupby("group", observed=True)}
    stats = {m: compare(arms, 1, m) for m in metrics}
    result.update(arms=means, effects=stats, versus_holdout=holdout_comparison(frame), support_logged_actions=(
        frame[frame["group"].eq(-2)].groupby("action")["action"].size().to_dict()))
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
    result["alerts"] = serious
    if serious:
        return result
    primary, long, profit = (stats[metric] for metric in ("outcome", "long_outcome", "profit"))
    cost = stats["cost"]
    result["cost_per_incremental_outcome"] = (cost["effect"] / primary["effect"]
                                               if cost and primary and primary["effect"] > 0 else None)
    margins = spec.online
    if ((primary and primary["upper"] < -margins.harm_margin)
        or (long and long["upper"] < -margins.long_margin)
        or (profit and profit["upper"] < -margins.profit_margin)):
        result["decision"] = "revert"
    elif not all([primary, long, profit]):
        result["decision"] = "wait" if audits["pending_primary"] or audits["pending_long"] else "investigate"
    elif (primary["lower"] >= margins.minimum_lift and long["lower"] >= -margins.long_margin
          and profit["lower"] >= -margins.profit_margin):
        result["decision"] = "advance"
    else:
        result["decision"] = "hold"
    return result


def monitor(reference: pd.DataFrame, current: pd.DataFrame, online: dict, models: FittedModels,
            spec: RoundSpec) -> dict:
    _, drift = support(reference, current, spec.features)
    flags = []
    if drift["outside_share"] > spec.max_ood:
        flags.append({"metric": "outside_share", "threshold": spec.max_ood, "action": "Fall back to control for unsupported users"})
    for name, psi in drift["feature_psi"].items():
        if psi > spec.max_psi:
            flags.append({"metric": f"psi:{name}", "threshold": spec.max_psi, "action": "Investigate feature drift"})
    if online.get("decision") == "revert":
        flags.append({"metric": "randomized policy effects", "action": "Pause and review verified rollback"})
    flags.extend({"metric": "online check", "action": alert} for alert in online.get("alerts", []))
    current_scores = models.predict(current)[1]
    reference_scores = models.predict(reference)[1]
    return {**drift, "status": "investigate" if flags else "pass", "alerts": flags,
            "owner": "Experiment reviewer", "online_decision": online.get("decision"),
            "mature_randomized_effects": online.get("effects"),
            "exploration_action_counts": online.get("support_logged_actions", {}),
            "delivery": online["audit"].get("delivery"),
            "score_mean_before": reference_scores.mean(axis=0).tolist(),
            "score_mean_after": current_scores.mean(axis=0).tolist()}


def _difference(a: pd.Series, b: pd.Series, z: float = 1.96) -> dict | None:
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
    return {POLICY_NAMES[str(arm)]: {metric: _difference(joined.loc[joined["group"].eq(arm), metric], holdout[metric])
                                     for metric in ("outcome", "profit", "long_outcome")}
            for arm in (0, 1)}


def _alerts(weeks: list[dict], spec: RoundSpec, probabilities: np.ndarray) -> list[dict]:
    alerts = []
    for w in weeks:
        checks = [
            (w["data"]["outside_share"] > spec.max_ood, "Data", "outside support",
             "Fall back to control for unsupported users"),
            (w["data"]["max_psi"] > spec.max_psi, "Data", f"PSI {w['data']['top_psi_feature']}",
             "Investigate feature drift"),
            (abs(w["treatment"]["holdout_share"] - spec.online.holdout_share) > 0.01, "Treatment", "holdout share",
             "Check assignment configuration"),
            (w["treatment"]["exploration_min_action_share"] < 0.5 * probabilities.min(), "Treatment",
             "exploration support", "Restore exploration probabilities"),
            (bool(w["effect"]["cumulative_lift"]) and w["effect"]["cumulative_lift"]["upper"] < -spec.online.harm_margin,
             "Effect", "cumulative lift vs holdout", "Pause the ramp and follow the rollback rule"),
            (bool(w["policy"]["cumulative_long"]) and w["policy"]["cumulative_long"]["upper"] < -spec.online.long_margin,
             "Policy", "cumulative 28-day orders vs holdout", "Review the long-term guardrail"),
        ]
        alerts.extend({"week": w["week"], "dimension": dimension, "metric": metric, "action": action}
                      for hit, dimension, metric, action in checks if hit)
    return alerts


def weekly_monitoring(reference: pd.DataFrame, models: FittedModels, adapter: ExperimentAdapter, spec: RoundSpec,
                      start: pd.Timestamp, serve_candidate: bool) -> dict:
    """Simulated production weeks after the policy test: data, treatment, effect and policy monitors.

    Users come from the adapter's own generative process with fixed seeds; nothing is shifted on purpose.
    Each weekly cohort is read when its 7-day label matures; its 28-day label is read only if it has matured
    by the dashboard date (the last cohort's 7-day read). The harm and long-term rules use the cumulative
    comparison with the holdout, with Bonferroni-adjusted intervals over the planned number of looks.
    """
    from scipy.stats import norm

    from app.agents.analysis import engagement

    weeks = []
    looks_z = float(norm.ppf(1 - 0.05 / (2 * spec.monitoring_weeks)))
    pooled = {"live": [], "holdout": [], "live_long": [], "holdout_long": []}
    read_at = start + pd.Timedelta(days=7 * (spec.monitoring_weeks - 1)) + pd.Timedelta(
        hours=spec.primary_hours + spec.label_lag_hours)
    shares = {-2: spec.online.exploration_share, -1: spec.online.holdout_share,
              1: 1 - spec.online.exploration_share - spec.online.holdout_share}
    probabilities = np.array([action.probability for action in spec.actions])
    for week in range(1, spec.monitoring_weeks + 1):
        cutoff = start + pd.Timedelta(days=7 * (week - 1))
        frame = adapter.snapshot("week", spec.weekly_users, spec.seed + 200 + week, cutoff)
        frame = frame.sort_values("user_id").reset_index(drop=True)
        outside, drift = support(reference, frame, spec.features)
        assigned = randomize(frame, shares, spec.seed + 250 + week, cutoff)
        assigned["action"] = 0
        serving = assigned["group"].eq(1).to_numpy()
        cohort = frame.loc[serving]
        actions, plan = policy_arrays(models, cohort, adapter.limits(cohort), spec, outside[serving],
                                      incumbent=not serve_candidate)
        assigned.loc[serving, "action"] = actions
        explore = assigned["group"].eq(-2).to_numpy()
        rng = np.random.default_rng(spec.seed + 270 + week)
        # Exploration uses the design probabilities over actions the user is eligible for, as in run_online.
        weights = np.isfinite(adapter.limits(frame.loc[explore])) * probabilities
        weights /= weights.sum(axis=1, keepdims=True)
        draws = (rng.random(len(weights))[:, None] > weights.cumsum(axis=1)).sum(axis=1)
        assigned.loc[explore, "action"] = np.minimum(draws, len(spec.actions) - 1)
        trial = adapter.observe(frame, assigned.copy(), spec.seed + 300 + week)
        data = (assigned.merge(frame.drop(columns="stratum"), on="user_id")
                .merge(trial.deliveries, on="user_id").merge(trial.outcomes, on="user_id"))
        data["profit"] = data["gross_value"] - data["cost"]
        primary_ready = data["primary_available_at"] <= read_at
        long_ready = data["long_available_at"] <= read_at
        data.loc[~primary_ready, ["outcome", "profit", "cost"]] = np.nan
        data.loc[~long_ready, "long_outcome"] = np.nan
        live, holdout = data[data["group"].eq(1)], data[data["group"].eq(-1)]
        pooled["live"].append(live["outcome"])
        pooled["holdout"].append(holdout["outcome"])
        pooled["live_long"].append(live["long_outcome"])
        pooled["holdout_long"].append(holdout["long_outcome"])
        cumulative_lift = _difference(pd.concat(pooled["live"]), pd.concat(pooled["holdout"]), looks_z)
        cumulative_long = _difference(pd.concat(pooled["live_long"]), pd.concat(pooled["holdout_long"]), looks_z)
        long_read = cutoff + pd.Timedelta(hours=spec.long_hours + spec.label_lag_hours)
        lift = _difference(live["outcome"], holdout["outcome"])
        cost = _difference(live["cost"], holdout["cost"])
        _, predicted = models.predict(live)
        treated = live["action"].to_numpy() > 0
        chosen = predicted[np.arange(len(live)), live["action"].to_numpy(int)]
        segments = {}
        for name, labels, holdout_labels in (("Lifecycle", live["lifecycle"], holdout["lifecycle"]),
                                             ("Engagement", engagement(live), engagement(holdout))):
            for value in sorted(labels.unique()):
                rows = (labels == value).to_numpy()
                segments[f"{name}: {value}"] = {
                    "predicted_effect_treated": float(chosen[rows & treated].mean()) if (rows & treated).any() else None,
                    "observed_lift": _difference(live.loc[rows, "outcome"],
                                                 holdout.loc[(holdout_labels == value).to_numpy(), "outcome"])}
        explored = data.loc[data["group"].eq(-2), "action"].value_counts(normalize=True)
        weeks.append({
            "week": week, "cutoff": cutoff.isoformat(), "users": len(frame),
            "primary_read_at": (cutoff + pd.Timedelta(hours=spec.primary_hours + spec.label_lag_hours)).isoformat(),
            "long_read_at": long_read.isoformat() if long_read <= read_at else None,
            "data": {"outside_share": drift["outside_share"], "max_psi": max(drift["feature_psi"].values()),
                     "top_psi_feature": max(drift["feature_psi"], key=drift["feature_psi"].get),
                     "primary_mature": float(primary_ready.mean()), "long_mature": float(long_ready.mean())},
            "treatment": {"holdout_share": float(data["group"].eq(-1).mean()),
                          "exploration_share": float(data["group"].eq(-2).mean()),
                          "treated_share_serving": float(treated.mean()),
                          "serving_action_mix": {spec.actions[a].name: float((live["action"] == a).mean())
                                                 for a in range(len(spec.actions))},
                          "exploration_min_action_share": float(
                              explored.reindex(range(len(spec.actions)), fill_value=0).min()),
                          "delivery_failure": float(1 - live.loc[treated, "delivered"].eq(True).mean())
                          if treated.any() else 0.0,
                          "budget_utilization": plan["budget_utilization"]},
            "effect": {"lift_vs_holdout": lift, "cumulative_lift": cumulative_lift,
                       "profit_vs_holdout": _difference(live["profit"], holdout["profit"]),
                       "predicted_effect_treated": float(chosen[treated].mean()) if treated.any() else None,
                       "segments": segments},
            "policy": {"cost_per_user": float(live["cost"].mean()) if live["cost"].notna().any() else None,
                       "cost_per_incremental_orderer": cost["effect"] / lift["effect"]
                       if cost and lift and lift["effect"] > 0 else None,
                       "long_vs_holdout": _difference(live["long_outcome"], holdout["long_outcome"]),
                       "cumulative_long": cumulative_long}})
    return {"serving_policy": "Candidate" if serve_candidate else "Incumbent", "read_at": read_at.isoformat(),
            "looks": spec.monitoring_weeks, "cumulative_confidence": 1 - 0.05 / spec.monitoring_weeks,
            "weeks": weeks, "alerts": _alerts(weeks, spec, probabilities),
            "thresholds": {"max_ood": spec.max_ood, "max_psi": spec.max_psi, "harm_margin": spec.online.harm_margin,
                           "long_margin": spec.online.long_margin, "holdout_share": spec.online.holdout_share},
            "note": "Simulated weeks from the same generator. Weekly intervals are descriptive. The harm and "
                    "long-term rules use the cumulative holdout comparison with Bonferroni-adjusted intervals."}
