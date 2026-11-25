"""Point-in-time checks, randomized assignment, and intention-to-treat inference."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from app.agents.contracts import RoundSpec, Trial
from app.causal.experiment import standardized_mean_diff

KEY = "user_id"


def snapshot_report(frame: pd.DataFrame, spec: RoundSpec, cutoff: pd.Timestamp) -> dict:
    columns = {KEY, "stratum", "feature_at", "available_at", spec.cuped, *spec.features, *spec.segments}
    missing = sorted(columns.difference(frame))
    if missing:
        return {"status": "investigate", "missing_columns": missing}
    late = (frame["feature_at"].isna() | frame["available_at"].isna()
            | frame["feature_at"].gt(cutoff) | frame["available_at"].gt(cutoff)
            | frame["available_at"].lt(frame["feature_at"]))
    bad = ~np.isfinite(frame[list(dict.fromkeys((*spec.features, spec.cuped)))].to_numpy(dtype=float)).all(axis=1)
    duplicate = int(frame[KEY].duplicated().sum())
    null_keys = int(frame[[KEY, "stratum"]].isna().any(axis=1).sum())
    return {"status": "investigate" if late.any() or bad.any() or duplicate or null_keys or frame.empty else "pass",
            "rows": len(frame), "duplicate_users": duplicate, "missing_keys": null_keys,
            "late_or_invalid_feature_rows": int(late.sum()), "invalid_feature_rows": int(bad.sum()),
            "cutoff": cutoff.isoformat(), "feature_version": spec.feature_version,
            "strata": frame["stratum"].value_counts().to_dict()}


def randomize(snapshot: pd.DataFrame, shares: dict[int, float], seed: int, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Independent draws with prespecified probabilities within every stratum."""
    # Sort by stable IDs so a source file reorder does not change assignments.
    rows = snapshot[[KEY, "stratum"]].sort_values(KEY).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    rows["group"] = rng.choice(list(shares), len(rows), p=list(shares.values()))
    rows["propensity"] = rows["group"].map(shares)
    rows["assigned_at"] = cutoff
    return rows


def allocation(rows: pd.DataFrame, shares: dict[int, float]) -> dict:
    observed = rows.groupby("stratum", observed=True)["group"].value_counts().unstack(fill_value=0)
    observed = observed.reindex(columns=list(shares), fill_value=0)
    if observed.empty:
        return {"counts": {str(arm): 0 for arm in shares}, "srm_p": 0.0, "small_expected_strata": []}
    expected = observed.sum(axis=1).to_numpy()[:, None] * np.array(list(shares.values()))
    per_stratum = ((observed.to_numpy() - expected) ** 2 / expected).sum(axis=1)
    pooled = observed.sum(axis=0).to_numpy()
    exp = pooled.sum() * np.array(list(shares.values()))
    by_stratum = chi2.sf(per_stratum, len(shares) - 1)
    return {"counts": {str(arm): int(n) for arm, n in zip(shares, pooled, strict=True)},
            "expected_shares": {str(arm): share for arm, share in shares.items()},
            "srm_p": float(chi2.sf(((pooled - exp) ** 2 / exp).sum(), len(shares) - 1)),
            "stratum_srm_p": dict(zip(map(str, observed.index), by_stratum, strict=True)),
            "small_expected_strata": list(map(str, observed.index[(expected < 5).any(axis=1)]))}


def audit(snapshot: pd.DataFrame, expected: pd.DataFrame, trial: Trial, shares: dict[int, float],
          spec: RoundSpec, read_at: pd.Timestamp, *, policy_test: bool = False) -> tuple[dict, pd.DataFrame]:
    assigned, deliveries, outcomes = trial.assignments, trial.deliveries, trial.outcomes
    problems = []
    expected_ids = set(expected[KEY])
    for name, table in (("assignments", assigned), ("deliveries", deliveries), ("outcomes", outcomes)):
        ids = set(table[KEY])
        if table[KEY].duplicated().any() or ids - expected_ids or (name == "assignments" and ids != expected_ids):
            problems.append(f"{name}: duplicate, missing assignment, or unassigned users")
    cols = [KEY, "stratum", "group", "action", "propensity", "assigned_at"]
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

    primary_due = joined["assigned_at"] + pd.to_timedelta(spec.primary_hours + spec.label_lag_hours, unit="h")
    long_due = joined["assigned_at"] + pd.to_timedelta(spec.long_hours + spec.label_lag_hours, unit="h")
    pending_primary = joined["primary_available_at"].isna() | (read_at < primary_due) | (
        joined["primary_available_at"] > read_at) | joined["outcome"].isna()
    pending_long = joined["long_available_at"].isna() | (read_at < long_due) | (
        joined["long_available_at"] > read_at) | joined["long_outcome"].isna()
    active = joined["action"].ne(0)
    delivered = joined["delivered"].eq(True)
    timing_error = delivered & (joined["delivered_at"].isna()
                                | (joined["delivered_at"] < joined["assigned_at"])
                                | (joined["delivered_at"] >= joined["assigned_at"] +
                                   pd.to_timedelta(spec.primary_hours, unit="h")))
    actual = joined["actual_action"]
    if ((delivered & ~active).any() or timing_error.any()
            or (delivered & actual.ne(joined["action"])).any()
            or (~delivered & actual.notna() & actual.ne(0)).any()):
        problems.append("Control contamination or delivery timing error.")
    if ((joined["primary_available_at"] < primary_due) | (joined["long_available_at"] < long_due)).any():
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


def interval(effect: float, se: float, alpha: float = 0.05) -> dict:
    z = norm.ppf(1 - alpha / 2)
    p = 2 * norm.sf(abs(effect) / se) if se else float(effect == 0)
    return {"effect": float(effect), "lower": float(effect - z * se), "upper": float(effect + z * se),
            "se": float(se), "p": float(p), "confidence": 1 - alpha}


def compare(frame: pd.DataFrame, arm: int, metric: str, alpha: float = 0.05,
            adjustment: str | None = None, reference: int = 0) -> dict | None:
    target = frame[frame["group"].isin([reference, arm])]
    if target.empty or target[metric].isna().any():
        return None
    groups = list(target.groupby("stratum", observed=True))
    weights = frame["stratum"].value_counts(normalize=True)
    if len(groups) != len(weights) or any(set(rows["group"]) != {reference, arm} or rows["group"].value_counts().min() < 2
           for _, rows in groups):
        return None
    theta = 0.0
    if adjustment:
        centered = target[[metric, adjustment]] - target.groupby(
            ["stratum", "group"], observed=True)[[metric, adjustment]].transform("mean")
        denom = (centered[adjustment] ** 2).sum()
        if denom > 0:
            theta = float((centered[metric] * centered[adjustment]).sum() / denom)
    estimate, variance = 0.0, 0.0
    for key, rows in groups:
        weight = weights[key]
        adjusted = rows[metric] - theta * rows[adjustment] if adjustment else rows[metric]
        a, b = adjusted[rows["group"] == arm], adjusted[rows["group"] == reference]
        estimate += weight * (a.mean() - b.mean())
        variance += weight ** 2 * (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {**interval(estimate, np.sqrt(variance), alpha), "n": len(target), "cuped_theta": theta}


def read_treatment(frame: pd.DataFrame, spec: RoundSpec) -> dict:
    main = frame[frame["group"] >= 0]
    metrics = ["outcome", "orders", "cost", "profit", "long_outcome"]
    by_arm = {str(key): {"n": len(rows), "orders_users": int(rows["outcome"].sum()),
                         **{m: float(rows[m].mean()) if rows[m].notna().all() else None for m in metrics}}
              for key, rows in frame.groupby("group")}
    comparisons = {}
    for arm in range(1, len(spec.actions)):
        tests = len(spec.actions) - 1
        raw = compare(main, arm, "outcome", 0.05 / tests)
        adjusted = compare(main, arm, "outcome", 0.05 / tests, spec.cuped)
        if adjusted:
            adjusted["p_bonferroni"] = min(1.0, adjusted["p"] * tests)
        result = {m: compare(main, arm, m) for m in metrics[1:]}
        result["raw_difference"] = by_arm[str(arm)]["outcome"] - by_arm["0"]["outcome"]
        result["primary_standardized"] = raw
        result["primary_cuped"] = adjusted
        for name, effect in (("incremental_user_cost", adjusted), ("incremental_order_cost", result["orders"])):
            result[name] = (result["cost"]["effect"] / effect["effect"]
                            if result["cost"] and effect and effect["effect"] > 0 else None)
        comparisons[str(arm)] = result
    segments = {}
    for name in spec.segments:
        segments[name] = {}
        for value, rows in main.groupby(name, observed=True):
            segments[name][str(value)] = {str(arm): compare(rows, arm, "outcome")
                                          for arm in range(1, len(spec.actions))}
    return {"arms": by_arm, "comparisons": comparisons, "exploratory_segments": segments,
            "family_alpha": 0.05, "holdout_group": "-1"}


def design_power(arm_size: int, baseline: float, lift: float, alpha: float) -> dict:
    if not 0 < baseline < baseline + lift < 1:
        return {"available": False}
    effect = abs(proportion_effectsize(baseline + lift, baseline))
    test = NormalIndPower()
    return {"baseline": baseline, "minimum_effect": lift, "per_arm": arm_size, "alpha_two_sided": alpha,
            "approximate_power": float(test.power(effect, arm_size, alpha)),
            "required_per_arm_at_80pct": int(np.ceil(test.solve_power(effect, power=0.8, alpha=alpha)))}
