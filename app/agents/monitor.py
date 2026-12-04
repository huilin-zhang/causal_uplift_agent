"""Monitor · watches the live policy: data, treatment, effect and policy alerts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.agents.contracts import ExperimentAdapter, RoundSpec
from app.agents.diagnose import support
from app.agents.estimate_models import FittedModels
from app.agents.estimate_segments import engagement
from app.agents.etl import extract
from app.agents.online_test import mean_difference
from app.agents.policy import CandidatePolicy, policy_arrays, positive_share
from app.agents.record import save_frame, save_trial
from app.agents.treatment_assignment import randomize, stable_uniform


def monitor(reference: pd.DataFrame, current: pd.DataFrame, online: dict, models: FittedModels,
            spec: RoundSpec, candidate: CandidatePolicy) -> dict:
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
    current_scores = models.predict(current, candidate.model)[1]
    reference_scores = models.predict(reference, candidate.model)[1]
    return {**drift, "status": "investigate" if flags else "pass", "alerts": flags,
            "owner": "Experiment reviewer", "online_decision": online.get("decision"),
            "mature_randomized_effects": online.get("effects"),
            "exploration_action_counts": online.get("support_logged_actions", {}),
            "delivery": online["audit"].get("delivery"),
            "score_mean_before": reference_scores.mean(axis=0).tolist(),
            "score_mean_after": current_scores.mean(axis=0).tolist()}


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
             "Policy", "cumulative long-window outcome vs holdout", "Review the long-term guardrail"),
        ]
        alerts.extend({"week": w["week"], "dimension": dimension, "metric": metric, "action": action}
                      for hit, dimension, metric, action in checks if hit)
    return alerts


def weekly_monitoring(reference: pd.DataFrame, models: FittedModels, adapter: ExperimentAdapter, spec: RoundSpec,
                      start: pd.Timestamp, serve_candidate: bool, save_to: Path | None = None, *,
                      candidate: CandidatePolicy, model_version: str = "") -> dict:
    """Simulated production weeks after the policy test: data, treatment, effect and policy monitors.

    With `save_to` (the release's data folder), each week's users and trial are saved there as
    week<w>_snapshot, week<w>_assignments, week<w>_delivery and week<w>_outcomes (.parquet).

    The serving policy is the online test's candidate policy (stage 7's recommendation, `candidate`) when the
    online test advanced, otherwise the incumbent; `model_version` is the version ID the online test logged.

    Users come from the adapter's own generative process with fixed seeds; nothing is shifted on purpose.
    Each weekly cohort is read when its primary label matures; its long-window label is read only if it has
    matured by the dashboard date (the last cohort's primary read). The harm and long-term rules use the cumulative
    comparison with the holdout, with Bonferroni-adjusted intervals over the planned number of looks.
    """
    from scipy.stats import norm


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
        frame = extract(adapter, "week", spec.weekly_users, spec.seed + 200 + week, cutoff)  # ETL generates the week
        frame = frame.sort_values("user_id").reset_index(drop=True)
        outside, drift = support(reference, frame, spec.features)
        # Same salt every week: a user seen in several weeks must stay in the same arm.
        assigned = randomize(frame, shares, spec.seed + 250, cutoff)
        assigned["action"] = 0
        serving = assigned["group"].eq(1).to_numpy()
        cohort = frame.loc[serving]
        actions, plan = policy_arrays(models, cohort, adapter.limits(cohort), spec, outside[serving],
                                      candidate=candidate, incumbent=not serve_candidate)
        positive = positive_share(models, cohort, adapter.limits(cohort), outside[serving], candidate)
        assigned.loc[serving, "action"] = actions
        explore = assigned["group"].eq(-2).to_numpy()
        # Exploration uses the design probabilities over actions the user is eligible for, as in run_online.
        weights = np.isfinite(adapter.limits(frame.loc[explore])) * probabilities
        weights /= weights.sum(axis=1, keepdims=True)
        u = stable_uniform(assigned.loc[explore, "user_id"], spec.seed + 270)
        draws = (u[:, None] > weights.cumsum(axis=1)).sum(axis=1)
        assigned.loc[explore, "action"] = np.minimum(draws, len(spec.actions) - 1)
        trial = adapter.observe(frame, assigned.copy(), spec.seed + 300 + week)
        if save_to is not None:
            save_frame(save_to, f"week{week}_snapshot", frame)
            save_trial(save_to, f"week{week}", trial)
        data = (assigned.merge(frame.drop(columns="stratum"), on="user_id")
                .merge(trial.deliveries, on="user_id").merge(trial.outcomes, on="user_id"))
        data["profit"] = data["gross_value"] - data["cost"]
        primary_ready = data["primary_available_time"] <= read_at
        long_ready = data["long_available_time"] <= read_at
        data.loc[~primary_ready, ["outcome", "profit", "cost"]] = np.nan
        data.loc[~long_ready, "long_outcome"] = np.nan
        live, holdout = data[data["group"].eq(1)], data[data["group"].eq(-1)]
        pooled["live"].append(live["outcome"])
        pooled["holdout"].append(holdout["outcome"])
        pooled["live_long"].append(live["long_outcome"])
        pooled["holdout_long"].append(holdout["long_outcome"])
        cumulative_lift = mean_difference(pd.concat(pooled["live"]), pd.concat(pooled["holdout"]), looks_z)
        cumulative_long = mean_difference(pd.concat(pooled["live_long"]), pd.concat(pooled["holdout_long"]), looks_z)
        long_read = cutoff + pd.Timedelta(hours=spec.long_hours + spec.label_lag_hours)
        lift = mean_difference(live["outcome"], holdout["outcome"])
        cost = mean_difference(live["cost"], holdout["cost"])
        _, predicted = models.predict(live, candidate.model)
        treated = live["action"].to_numpy() > 0
        chosen = predicted[np.arange(len(live)), live["action"].to_numpy(int)]
        segments = {}
        for name, labels, holdout_labels in (("Lifecycle", live["lifecycle"], holdout["lifecycle"]),
                                             ("Engagement", engagement(live), engagement(holdout))):
            for value in sorted(labels.unique()):
                rows = (labels == value).to_numpy()
                segments[f"{name}: {value}"] = {
                    "predicted_effect_treated": float(chosen[rows & treated].mean()) if (rows & treated).any() else None,
                    "observed_lift": mean_difference(live.loc[rows, "outcome"],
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
                          "budget_utilization": plan["budget_utilization"], "positive_share": positive},
            "effect": {"lift_vs_holdout": lift, "cumulative_lift": cumulative_lift,
                       "profit_vs_holdout": mean_difference(live["profit"], holdout["profit"]),
                       "predicted_effect_treated": float(chosen[treated].mean()) if treated.any() else None,
                       "segments": segments},
            "policy": {"cost_per_user": float(live["cost"].mean()) if live["cost"].notna().any() else None,
                       "cost_per_incremental_orderer": cost["effect"] / lift["effect"]
                       if cost and lift and lift["effect"] > 0 else None,
                       "long_vs_holdout": mean_difference(live["long_outcome"], holdout["long_outcome"]),
                       "cumulative_long": cumulative_long}})
    return {"serving_policy": "Candidate" if serve_candidate else "Incumbent",
            "model_version": model_version if serve_candidate else "incumbent rule",
            "candidate_policy": candidate.as_dict(), "read_at": read_at.isoformat(),
            "looks": spec.monitoring_weeks, "cumulative_confidence": 1 - 0.05 / spec.monitoring_weeks,
            "weeks": weeks, "alerts": _alerts(weeks, spec, probabilities),
            "thresholds": {"max_ood": spec.max_ood, "max_psi": spec.max_psi, "harm_margin": spec.online.harm_margin,
                           "long_margin": spec.online.long_margin, "holdout_share": spec.online.holdout_share},
            "note": "Simulated weeks from the same generator. Weekly intervals are descriptive. The harm and "
                    "long-term rules use the cumulative holdout comparison with Bonferroni-adjusted intervals."}
