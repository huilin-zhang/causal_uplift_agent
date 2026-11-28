"""Data diagnose · assignment audit, balance, leakage, shift and support checks."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from app.agents.contracts import KEY, RoundSpec, Trial
from app.agents.treatment_assignment import allocation
from app.causal.experiment import standardized_mean_diff
from app.causal.learners import _clf

SHALLOW = {"n_estimators": 80, "num_leaves": 8, "min_child_samples": 200, "n_jobs": 2}


def _hanley_se(auc: float, positives: int, negatives: int) -> float:
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    return float(np.sqrt((auc * (1 - auc) + (positives - 1) * (q1 - auc ** 2)
                          + (negatives - 1) * (q2 - auc ** 2)) / (positives * negatives)))


def _density(values: np.ndarray, grid: np.ndarray) -> list[float]:
    """Smooth density curve (Gaussian kernel): the area under it is 1, so groups of any size compare fairly."""
    from scipy.ndimage import gaussian_filter1d

    step = grid[1] - grid[0]
    counts = np.histogram(values, np.append(grid - step / 2, grid[-1] + step / 2))[0].astype(float)
    # Silverman's rule sets the smoothing width; the floor keeps near-constant scores from becoming a needle.
    width = max(1.06 * float(np.std(values)) * len(values) ** -0.2, 2 * step)
    smooth = gaussian_filter1d(counts, width / step, mode="constant")
    return (smooth / max(smooth.sum() * step, 1e-12)).tolist()


def assignment_check(joined: pd.DataFrame, spec: RoundSpec, seed: int) -> dict:
    """Can pre-treatment features predict the assigned arm? Out-of-fold ROC AUC for each arm vs control.

    Shares are equal in every stratum, so the true AUC is 0.5 and the pair propensity is 0.5.
    The flag is a practical bound on the lower confidence limit, not a significance test.
    """
    main = joined[joined["group"].ge(0)]
    strata = pd.get_dummies(main["stratum"], dtype=float)
    strata.columns = [f"stratum_{i}" for i in range(strata.shape[1])]
    x_all = pd.concat([main[list(spec.features)].astype(float), strata], axis=1)
    out = {}
    bins = np.linspace(0.3, 0.7, 21)
    grid = np.linspace(0.0, 1.0, 501)
    for arm in range(1, len(spec.actions)):
        rows = main["group"].isin([0, arm]).to_numpy()
        x, t = x_all[rows].reset_index(drop=True), (main.loc[rows, "group"] == arm).to_numpy(int)
        score = np.zeros(len(t))
        for fold, (fit, held) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(x, t)):
            model = _clf(seed + fold, SHALLOW).fit(x.iloc[fit], t[fit])
            score[held] = model.predict_proba(x.iloc[held])[:, 1]
        auc = float(roc_auc_score(t, score))
        se = _hanley_se(auc, int(t.sum()), int((1 - t).sum()))
        clipped = np.clip(score, bins[0], bins[-1] - 1e-9)
        out[str(arm)] = {"auc": auc, "lower": auc - 1.96 * se, "upper": auc + 1.96 * se, "n": int(len(t)),
                         "design_propensity": 0.5, "score_range": [float(score.min()), float(score.max())],
                         "histogram": {"edges": bins.tolist(),
                                       "control": np.histogram(clipped[t == 0], bins)[0].tolist(),
                                       "treated": np.histogram(clipped[t == 1], bins)[0].tolist()},
                         "density": {"grid": grid.tolist(), "control": _density(score[t == 0], grid),
                                     "treated": _density(score[t == 1], grid)}}
    return {"arms": out, "flag_lower_above": 0.55, "method": "A five-fold out-of-fold LightGBM model uses user attributes and strata to predict "
                  "whether a user received the coupon for each coupon-vs-no-coupon pair"}


def leakage_check(joined: pd.DataFrame, spec: RoundSpec, cutoff: pd.Timestamp) -> dict:
    """Timing, contract and an outcome-predictability screen for each feature."""
    main = joined[joined["group"].ge(0) & joined["outcome"].notna()]
    single = {}
    for name in spec.features:
        value = main[name].astype(float)
        auc = roc_auc_score(main["outcome"], value) if value.nunique() > 1 else 0.5
        single[name] = float(max(auc, 1 - auc))
    reserved = {"group", "action", "outcome", "long_outcome", "orders", "gross_value", "cost", "delivered",
                "redeemed", "policy", "shown", "claimed", "actual_action"}
    # Time order: feature_time <= available_time <= snapshot_time <= assigned_time (snapshot_time is the cutoff).
    snapshot = joined["snapshot_time"] if "snapshot_time" in joined else pd.Series(cutoff, index=joined.index)
    late = int((joined["available_time"] > cutoff).sum() + (joined["feature_time"] > joined["assigned_time"]).sum()
               + (joined["available_time"] > snapshot).sum() + (snapshot > joined["assigned_time"]).sum())
    return {"post_assignment_in_contract": sorted(reserved.intersection(spec.features)),
            "rows_available_after_assignment": late, "single_feature_outcome_auc": single,
            "flag_auc_above": 0.90, "feature_version": spec.feature_version}


def diagnostics_review(stage: dict, snapshot: dict, assignment: dict, leakage: dict, shift: dict,
                       spec: RoundSpec) -> dict:
    allocation = stage["allocation"]
    worst_smd = max((abs(v) for pair in stage.get("balance_smd", {}).values() for v in pair.values()), default=0.0)
    worst_auc = max(arm["lower"] for arm in assignment["arms"].values())
    mature = 1 - stage.get("pending_primary", 0) / max(sum(a["assigned"] for a in stage["delivery"].values()), 1)
    checks = [
        ("1. Schema and timestamps", snapshot["status"] == "pass" and leakage["rows_available_after_assignment"] == 0,
         f"{snapshot['rows']:,} rows, {snapshot['duplicate_users']} duplicate keys, "
         f"{snapshot['late_or_invalid_feature_rows']} late feature rows",
         "No duplicate keys; every feature available before the cutoff"),
        ("2. Sample ratio mismatch", allocation["srm_p"] >= spec.srm_alpha,
         f"chi-square p = {allocation['srm_p']:.3f}", f"p ≥ {spec.srm_alpha}"),
        ("3. Pre-treatment balance", worst_smd <= spec.max_smd, f"largest |SMD| = {worst_smd:.3f}",
         f"|SMD| ≤ {spec.max_smd}"),
        ("4. Assignment predictability and overlap", worst_auc <= assignment["flag_lower_above"],
         f"highest lower 95% limit of assignment AUC = {worst_auc:.3f}",
         f"lower limit ≤ {assignment['flag_lower_above']}; design propensity 0.5 in every pair"),
        ("5. Leakage and serving parity", not leakage["post_assignment_in_contract"] and
         max(leakage["single_feature_outcome_auc"].values()) < leakage["flag_auc_above"],
         f"max single-feature outcome AUC = {max(leakage['single_feature_outcome_auc'].values()):.3f}; "
         f"post-assignment fields in contract: {len(leakage['post_assignment_in_contract'])}",
         f"No post-assignment fields; single-feature AUC < {leakage['flag_auc_above']}"),
        ("6. Shift and support", shift["outside_share"] <= spec.max_ood and max(shift["feature_psi"].values()) <= spec.max_psi,
         f"{shift['outside_share']:.2%} of the next serving cohort outside support; max PSI = "
         f"{max(shift['feature_psi'].values()):.3f}", f"outside share ≤ {spec.max_ood:.0%}; PSI ≤ {spec.max_psi}"),
        ("7. Label maturity", stage.get("pending_primary", 0) == 0,
         f"{mature:.1%} of primary outcomes mature at the read", "100% mature, equal across arms"),
    ]
    rows = [{"step": name, "passed": bool(ok), "result": result, "rule": rule} for name, ok, result, rule in checks]
    failed = [row["step"] for row in rows if not row["passed"]]
    if not failed:
        verdict, text = "proceed", ("All seven diagnostics pass. Randomization worked as designed and every "
                                    "outcome is mature, so the data can be used for estimation (stage 4).")
    elif failed == ["7. Label maturity"]:
        verdict, text = "wait", "Outcomes are still maturing. Wait for the full window before estimating."
    else:
        verdict, text = "investigate", f"Do not estimate yet. Failed: {', '.join(failed)}."
    return {"verdict": verdict, "summary": text, "checks": rows}


def audit(snapshot: pd.DataFrame, expected: pd.DataFrame, trial: Trial, shares: dict[int, float],
          spec: RoundSpec, read_at: pd.Timestamp, *, policy_test: bool = False) -> tuple[dict, pd.DataFrame]:
    assigned, deliveries, outcomes = trial.assignments, trial.deliveries, trial.outcomes
    problems = []
    expected_ids = set(expected[KEY])
    for name, table in (("assignments", assigned), ("deliveries", deliveries), ("outcomes", outcomes)):
        ids = set(table[KEY])
        if table[KEY].duplicated().any() or ids - expected_ids or (name == "assignments" and ids != expected_ids):
            problems.append(f"{name}: duplicate, missing assignment, or unassigned users")
    cols = [KEY, "stratum", "group", "action", "propensity", "assigned_time"]
    if not assigned[cols].sort_values(KEY).reset_index(drop=True).equals(
        expected[cols].sort_values(KEY).reset_index(drop=True)
    ):
        problems.append("Assignment ledger differs from the frozen assignment.")
    ratio = allocation(expected, shares)
    reliable = [p for key, p in ratio.get("stratum_srm_p", {}).items()
                if key not in ratio["small_expected_strata"]]
    if ratio["srm_p"] < spec.srm_alpha or any(p < spec.srm_alpha / max(len(reliable), 1) for p in reliable):
        problems.append("Sample ratio mismatch.")
    if problems:
        return {"status": "investigate", "problems": problems, "allocation": ratio}, pd.DataFrame()

    joined = (expected.merge(snapshot.drop(columns="stratum"), on=KEY, validate="one_to_one")
              .merge(deliveries, on=KEY, how="left", validate="one_to_one")
              .merge(outcomes, on=KEY, how="left", validate="one_to_one"))
    balance = {}
    comparison_groups = [0, 1] if policy_test else list(range(len(spec.actions)))
    for left, right in itertools.combinations(comparison_groups, 2):
        group = joined[joined["group"].isin([left, right])]
        counts = group["group"].value_counts()
        if not {left, right}.issubset(counts.index) or counts.min() < spec.min_arm_n:
            problems.append(f"Insufficient assignment support for groups {left} and {right}.")
            continue
        smd = standardized_mean_diff(group[list(spec.features)], (group["group"] == right).to_numpy())
        balance[f"{right} vs {left}"] = smd.to_dict()
        if smd.abs().max() > spec.max_smd:
            problems.append(f"Balance threshold exceeded for groups {left} and {right}.")

    lag = pd.to_timedelta(spec.label_lag_hours, unit="h")
    window_end = joined["assigned_time"] + pd.to_timedelta(spec.primary_hours, unit="h")
    if "outcome_window_end_time" in joined and (joined["outcome_window_end_time"].ne(window_end)).any():
        problems.append("outcome_window_end_time differs from assigned_time + primary_hours.")
    primary_due = window_end + lag
    long_due = joined["assigned_time"] + pd.to_timedelta(spec.long_hours + spec.label_lag_hours, unit="h")
    pending_primary = joined["primary_available_time"].isna() | (read_at < primary_due) | (
        joined["primary_available_time"] > read_at) | joined["outcome"].isna()
    pending_long = joined["long_available_time"].isna() | (read_at < long_due) | (
        joined["long_available_time"] > read_at) | joined["long_outcome"].isna()
    active = joined["action"].ne(0)
    delivered = joined["delivered"].eq(True)
    timing_error = delivered & (joined["delivered_time"].isna()
                                | (joined["delivered_time"] < joined["assigned_time"])
                                | (joined["delivered_time"] >= joined["assigned_time"] +
                                   pd.to_timedelta(spec.treatment_hours, unit="h")))
    actual = joined["actual_action"]
    if ((delivered & ~active).any() or timing_error.any()
            or (delivered & actual.ne(joined["action"])).any()
            or (~delivered & actual.notna() & actual.ne(0)).any()):
        problems.append("Control contamination or delivery timing error.")
    if ((joined["primary_available_time"] < primary_due) | (joined["long_available_time"] < long_due)).any():
        problems.append("Outcome timestamp precedes the frozen maturity rule.")
    if not joined.loc[~pending_primary, "outcome"].isin([0, 1]).all():
        problems.append("Mature primary outcome must be binary.")
    numeric = joined.loc[~pending_primary, ["orders", "gross_value", "cost"]].to_numpy(float)
    if not np.isfinite(numeric).all() or (joined.loc[~pending_primary, "cost"] < 0).any():
        problems.append("Mature primary rows require finite orders, gross value and nonnegative cost.")
    if (joined.loc[~pending_primary & ~delivered, "cost"] > 0).any():
        problems.append("An undelivered action has treatment cost.")
    if not np.isfinite(joined.loc[~pending_long, "long_outcome"].to_numpy(float)).all():
        problems.append("Mature long outcome must be finite.")
    joined["profit"] = joined["gross_value"] - joined["cost"]
    joined.loc[pending_primary, ["outcome", "orders", "gross_value", "cost", "profit"]] = np.nan
    joined.loc[pending_long, "long_outcome"] = np.nan
    delivery_report = {}
    for key, rows in joined.groupby("group", observed=True):
        required = int(rows["action"].ne(0).sum())
        sent = int(rows["delivered"].eq(True).sum())
        delivery_report[str(key)] = {"assigned": len(rows), "intended": required, "delivered": sent,
                                    "failure_rate": (required - sent) / required if required else 0.0}
        for metric in ("shown", "claimed", "redeemed"):
            if metric in rows:
                delivery_report[str(key)][metric] = int(rows[metric].eq(True).sum())
        for metric in spec.online.operating_limits:
            values = rows[metric] if metric in rows else pd.Series(dtype="float")
            if len(values) != len(rows) or not values.isin([True, False]).all():
                problems.append(f"Missing or invalid operating metric: {metric}.")
            elif not pending_primary.loc[rows.index].any():
                delivery_report[str(key)][metric] = float(values.mean())
    return {"status": "investigate" if problems else "wait" if pending_primary.any() else "pass",
            "problems": problems, "allocation": ratio, "balance_smd": balance,
            "pending_primary": int(pending_primary.sum()), "pending_long": int(pending_long.sum()),
            "delivery": delivery_report, "overlap": {"minimum_logged_probability": float(joined["propensity"].min())},
            "read_at": read_at.isoformat()}, joined


def support(reference: pd.DataFrame, current: pd.DataFrame, features: tuple[str, ...]) -> tuple[np.ndarray, dict]:
    old, new = reference[list(features)], current[list(features)]
    outside = ~np.isfinite(new) | new.lt(old.min()) | new.gt(old.max())
    psi = {}
    for feature in features:
        bins = np.unique(np.quantile(old[feature], np.linspace(0, 1, 11)))
        if len(bins) <= 6:
            edges = np.r_[-np.inf, (bins[:-1] + bins[1:]) / 2, np.inf]
        else:
            edges = np.r_[-np.inf, bins[1:-1], np.inf]
        ref = np.histogram(old[feature], edges)[0] / len(old)
        now = np.histogram(new[feature], edges)[0] / len(new)
        ref, now = np.maximum(ref, 1e-6), np.maximum(now, 1e-6)
        psi[feature] = float(((now - ref) * np.log(now / ref)).sum())
    mask = outside.any(axis=1).to_numpy()
    return mask, {"rows": len(new), "outside_support": int(mask.sum()), "outside_share": float(mask.mean()),
                  "outside_by_feature": outside.sum().to_dict(), "feature_psi": psi}
