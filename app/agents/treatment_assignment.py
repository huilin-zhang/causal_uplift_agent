"""Treatment · runs the experiment and collects results: randomized assignment, power, arm tables and the
intention-to-treat read."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from app.agents.contracts import KEY, RoundSpec


def stable_uniform(ids: pd.Series | np.ndarray, salt: int | str) -> np.ndarray:
    """Map each user ID to a uniform number in [0, 1) using SHA-256 of "salt:id".

    The number depends only on the salt and the ID. It does not depend on row order, batch size, who else is
    in the batch, the Python version, or the process (Python's built-in hash() is randomized per process, so it
    is not used). The same user with the same salt always gets the same number.
    """
    return np.fromiter(
        (int.from_bytes(hashlib.sha256(f"{salt}:{uid}".encode()).digest()[:8], "big") / 2.0 ** 64 for uid in ids),
        dtype=float, count=len(ids))


def randomize(snapshot: pd.DataFrame, shares: dict[int, float], seed: int, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Deterministic hash bucketing: a user's arm is a pure function of (salt, user ID, shares).

    `seed` is the experiment salt. Keep it fixed for the whole experiment so a user who appears in several
    batches (e.g. weekly snapshots) stays in the same arm. Use a different salt for a different experiment.
    Each user is hashed independently, so allocation is Bernoulli-like: realized arm counts vary around the
    planned shares and the SRM check in `allocation` tests that.
    """
    rows = snapshot[[KEY, "stratum"]].sort_values(KEY).reset_index(drop=True)
    arms = list(shares)
    edges = np.cumsum(list(shares.values()))
    edges[-1] = np.inf  # float rounding must not leave a user outside the last bucket
    bucket = np.searchsorted(edges, stable_uniform(rows[KEY], seed), side="right")
    rows["group"] = np.array(arms)[bucket]
    rows["propensity"] = rows["group"].map(shares)
    rows["assigned_time"] = cutoff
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


def design_power(arm_size: int, baseline: float, lift: float, alpha: float) -> dict:
    if not 0 < baseline < baseline + lift < 1:
        return {"available": False}
    effect = abs(proportion_effectsize(baseline + lift, baseline))
    test = NormalIndPower()
    return {"baseline": baseline, "minimum_effect": lift, "per_arm": arm_size, "alpha_two_sided": alpha,
            "approximate_power": float(test.power(effect, arm_size, alpha)),
            "required_per_arm_at_80pct": int(np.ceil(test.solve_power(effect, power=0.8, alpha=alpha)))}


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


def arm_table(joined: pd.DataFrame, spec: RoundSpec, shares: dict[int, float]) -> list[dict]:
    rows = []
    for group, data in joined.groupby("group"):
        mature = data["outcome"].notna()
        name = "Long-term holdout" if group < 0 else spec.actions[int(group)].name
        rows.append({"group": int(group), "action": name, "planned_share": float(shares[int(group)]),
                     "assigned": len(data), "intended": int(data["action"].ne(0).sum()),
                     "delivered": int(data["delivered"].eq(True).sum()),
                     "shown": int(data["shown"].eq(True).sum()), "redeemed": int(data["redeemed"].eq(True).sum()),
                     "mature": int(mature.sum()), "orderers": int(data.loc[mature, "outcome"].sum()),
                     "rate": float(data.loc[mature, "outcome"].mean()) if mature.any() else None,
                     "cost_per_user": float(data.loc[mature, "cost"].mean()) if mature.any() else None,
                     "long_orders": float(data["long_outcome"].mean()) if data["long_outcome"].notna().all() else None})
    return rows


def maturity_by_arm(joined: pd.DataFrame) -> list[dict]:
    return [{"group": int(group), "assigned": len(data), "primary_mature": int(data["outcome"].notna().sum()),
             "long_mature": int(data["long_outcome"].notna().sum())}
            for group, data in joined.groupby("group")]
