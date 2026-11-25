"""Stage reports that the round record shows next to the gate decisions.

Each function returns plain JSON-ready values. Sections refer to docs/analysis_framework/uplift_analysis_pipeline.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from app.agents.contracts import RoundSpec
from app.causal.learners import _clf

SHALLOW = {"n_estimators": 80, "num_leaves": 8, "min_child_samples": 200, "n_jobs": 2}
CATEGORIES = ("lifecycle", "history_group", "threshold_band", "member")


def _iso(value) -> str | None:
    return None if pd.isna(value) else pd.Timestamp(value).isoformat()


# Section 1 · User snapshot --------------------------------------------------------------------

def describe_snapshot(frame: pd.DataFrame, spec: RoundSpec, cutoff: pd.Timestamp, screening: dict | None = None) -> dict:
    features = list(spec.features)
    values = frame[features].astype(float)
    quantiles = values.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    summary = [{"feature": name, "count": int(values[name].notna().sum()),
                "missing_share": float(values[name].isna().mean()), "mean": float(values[name].mean()),
                "sd": float(values[name].std()), "min": float(values[name].min()),
                **{f"p{int(q * 100)}": float(quantiles.loc[q, name]) for q in quantiles.index},
                "max": float(values[name].max())} for name in features]
    categorical = {name: {str(k): int(v) for k, v in frame[name].value_counts().sort_index().items()}
                   for name in CATEGORIES if name in frame}
    sample = frame.sort_values("user_id").head(12)
    columns = ["user_id", "lifecycle", "threshold_usd", *features, "feature_at", "available_at"]
    rows = []
    for record in sample[columns].to_dict("records"):
        rows.append({key: _iso(value) if key in ("feature_at", "available_at") else
                     (value.item() if hasattr(value, "item") else value) for key, value in record.items()})
    lag = (cutoff - frame["available_at"]).dt.total_seconds() / 3600
    flow = {"screened": int(len(frame) + sum((screening or {}).values())), "excluded": screening or {},
            "eligible": int(len(frame))}
    return {"summary": summary, "categorical": categorical, "sample_rows": rows, "cohort_flow": flow,
            "feature_at": {"min": _iso(frame["feature_at"].min()), "max": _iso(frame["feature_at"].max())},
            "available_at": {"min": _iso(frame["available_at"].min()), "max": _iso(frame["available_at"].max())},
            "hours_before_cutoff": {"min": float(lag.min()), "max": float(lag.max())},
            "unique_keys": int(frame["user_id"].nunique())}


# Section 2 · Treatment ------------------------------------------------------------------------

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


# Section 3 · Data diagnostics ----------------------------------------------------------------

def _hanley_se(auc: float, positives: int, negatives: int) -> float:
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    return float(np.sqrt((auc * (1 - auc) + (positives - 1) * (q1 - auc ** 2)
                          + (negatives - 1) * (q2 - auc ** 2)) / (positives * negatives)))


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
                                       "treated": np.histogram(clipped[t == 1], bins)[0].tolist()}}
    return {"arms": out, "flag_lower_above": 0.55, "method": "5-fold out-of-fold LightGBM on features and strata"}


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
    late = int((joined["available_at"] > cutoff).sum() + (joined["feature_at"] > joined["assigned_at"]).sum())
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


# Section 4.1 · Prediction baseline and segment uplift -----------------------------------------

def _diff(rows: pd.DataFrame, arm: int, alpha: float) -> dict | None:
    a, b = rows.loc[rows["group"] == arm, "outcome"], rows.loc[rows["group"] == 0, "outcome"]
    if len(a) < 2 or len(b) < 2:
        return None
    effect = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = norm.ppf(1 - alpha / 2)
    return {"effect": float(effect), "lower": float(effect - z * se), "upper": float(effect + z * se),
            "se": float(se), "n_arm": len(a), "n_control": len(b), "orders_arm": int(a.sum()),
            "orders_control": int(b.sum())}


def prediction_baseline(models, test: pd.DataFrame) -> dict:
    """Control-only outcome model: who orders without a coupon. Read on held-out control users."""
    control = test[test["group"].eq(0)]
    score = models.arm_models[0].m0.predict_proba(control[list(models.features)])[:, 1]
    deciles = pd.qcut(pd.Series(score).rank(method="first"), 10, labels=False)
    table = [{"decile": int(d) + 1, "n": int((deciles == d).sum()), "predicted": float(score[deciles == d].mean()),
              "observed": float(control["outcome"].to_numpy()[deciles == d].mean())} for d in range(10)]
    fpr, tpr, _ = roc_curve(control["outcome"], score)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))
    return {"rows": len(control), "auc": float(roc_auc_score(control["outcome"], score)),
            "log_loss": float(log_loss(control["outcome"], score, labels=[0, 1])),
            "base_rate": float(control["outcome"].mean()), "deciles": table,
            "roc": {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist()}}


def engagement(frame: pd.DataFrame) -> pd.Series:
    return pd.cut(frame["active_days_7d"], [-1, 1, 4, 7], labels=["Low (0–1 days)", "Moderate (2–4 days)",
                                                                  "High (5–7 days)"]).astype(str)


def segment_uplift(main: pd.DataFrame, train: pd.DataFrame, heldout: pd.DataFrame, spec: RoundSpec) -> dict:
    """Rule segments use every randomized user. k-means clusters are fit on train and read on held-out users."""
    arms = range(1, len(spec.actions))
    rules = {"Engagement (active days, last 7)": engagement(main), "Lifecycle": main["lifecycle"],
             "Order history (90 days)": main["history_group"], "Member": main["member"].map({0: "No", 1: "Yes"})}
    family = sum(series.nunique() for series in rules.values()) * len(arms)
    alpha = 0.05 / family
    rows = []
    for label, series in rules.items():
        for value in sorted(series.unique()):
            subset = main[series == value]
            for arm in arms:
                raw = _diff(subset, arm, 0.05)
                adjusted = _diff(subset, arm, alpha)
                if raw:
                    rows.append({"family": label, "segment": str(value), "arm": arm, **raw,
                                 "adj_lower": adjusted["lower"], "adj_upper": adjusted["upper"],
                                 "sparse": min(raw["n_arm"], raw["n_control"]) < spec.min_arm_n})
    scaler = StandardScaler().fit(train[list(spec.features)])
    km = KMeans(n_clusters=6, n_init=10, random_state=spec.seed).fit(scaler.transform(train[list(spec.features)]))
    labels = km.predict(scaler.transform(heldout[list(spec.features)]))
    centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=list(spec.features))
    clusters = []
    for cluster in range(6):
        subset = heldout[labels == cluster]
        clusters.append({"cluster": cluster + 1, "users": len(subset),
                         "profile": {name: float(centers.loc[cluster, name]) for name in
                                     ("active_days_7d", "orders_28d", "coupon_order_share_28d", "order_recency_days",
                                      "subtotal_median_90d")},
                         "effects": {str(arm): _diff(subset, arm, 0.05) for arm in arms}})
    return {"rules": rows, "family_size": family, "adjusted_alpha": alpha, "clusters": clusters,
            "cluster_rows": len(heldout), "note": "Exploratory. Bonferroni limits cover every segment and arm."}


# Section 4.2 · Effect distribution -----------------------------------------------------------

def effect_distribution(models, test: pd.DataFrame, spec: RoundSpec, truth: np.ndarray | None) -> dict:
    _, effects = models.predict(test)
    edges = np.linspace(-0.05, 0.15, 41)
    result = {}
    for arm in range(1, len(spec.actions)):
        values = effects[:, arm]
        item = {"p10": float(np.quantile(values, 0.1)), "median": float(np.median(values)),
                "p90": float(np.quantile(values, 0.9)), "mean": float(values.mean()),
                "share_negative": float((values < 0).mean()),
                "histogram": np.histogram(np.clip(values, edges[0], edges[-1] - 1e-9), edges)[0].tolist()}
        if truth is not None:
            item["true_mean"] = float((truth[:, arm] - truth[:, 0]).mean())
        interval = models.forest_interval(test, arm)
        if interval is not None:
            low, high = interval
            item["forest_interval_width"] = float(np.median(high - low))
            item["forest_share_excluding_zero"] = float(((low > 0) | (high < 0)).mean())
        result[str(arm)] = item
    by_segment = []
    for name, labels in (("Lifecycle", test["lifecycle"]), ("Engagement", engagement(test))):
        for value in sorted(labels.unique()):
            rows = (labels == value).to_numpy()
            by_segment.append({"family": name, "segment": str(value), "users": int(rows.sum()),
                               **{str(arm): float(effects[rows, arm].mean()) for arm in range(1, len(spec.actions))}})
    return {"model": models.selected, "edges": edges.tolist(), "arms": result, "by_segment": by_segment}
