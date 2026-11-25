"""Independent policy assignment, maturity gates, and monitoring evidence."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.rounds.contracts import ExperimentAdapter, RoundSpec
from app.rounds.models import FittedModels
from app.rounds.policy import policy_arrays
from app.rounds.trial import audit, compare, design_power, randomize, support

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
    result.update(arms=means, effects=stats, support_logged_actions=(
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
