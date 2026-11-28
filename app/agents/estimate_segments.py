"""Estimate · prediction baseline and segment uplift."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from app.agents.contracts import RoundSpec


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
             "Prior 90-day order count": main["prior_order_count_90d"], "Member": main["member"].map({0: "No", 1: "Yes"})}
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
