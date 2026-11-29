"""Estimate · segment uplift. The prediction baseline (4.1) is trained in estimate_baseline.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from app.agents.contracts import RoundSpec


def _diff(rows: pd.DataFrame, arm: int, alpha: float) -> dict | None:
    a, b = rows.loc[rows["group"] == arm, "outcome"], rows.loc[rows["group"] == 0, "outcome"]
    if len(a) < 2 or len(b) < 2:
        return None
    p1, p0 = a.mean(), b.mean()
    effect = p1 - p0
    se = np.sqrt(p1 * (1 - p1) / len(a) + p0 * (1 - p0) / len(b))  # the formula the report states
    z = norm.ppf(1 - alpha / 2)
    return {"effect": float(effect), "lower": float(effect - z * se), "upper": float(effect + z * se),
            "se": float(se), "n_arm": len(a), "n_control": len(b), "orders_arm": int(a.sum()),
            "orders_control": int(b.sum())}


ENGAGEMENT = ["Low (0–1 days)", "Moderate (2–4 days)", "High (5–7 days)"]
LIFECYCLE = ["new", "active", "dormant"]  # the report's row order; any other value follows in sorted order


def engagement(frame: pd.DataFrame) -> pd.Series:
    return pd.cut(frame["active_days_7d"], [-1, 1, 4, 7], labels=ENGAGEMENT).astype(str)


def _ordered(series: pd.Series, first: list[str]) -> list:
    values = list(series.unique())
    return [v for v in first if v in values] + sorted(v for v in values if v not in first)


def segment_uplift(main: pd.DataFrame, spec: RoundSpec) -> dict:
    """Rule segments and k-means clusters both use every randomized user. k-means sees only pre-treatment
    features, never the outcome, so fitting and reading the clusters on the same users does not bias the cells."""
    arms = range(1, len(spec.actions))
    rules = {"Engagement (active days, last 7)": engagement(main), "Lifecycle": main["lifecycle"],
             "Prior 90-day order count": main["prior_order_count_90d"], "Member": main["member"].map({0: "No", 1: "Yes"})}
    family = sum(series.nunique() for series in rules.values()) * len(arms)
    alpha = 0.05 / family
    rows = []
    order = {"Engagement (active days, last 7)": ENGAGEMENT, "Lifecycle": LIFECYCLE}
    for label, series in rules.items():
        for value in _ordered(series, order.get(label, [])):
            subset = main[series == value]
            for arm in arms:
                raw = _diff(subset, arm, 0.05)
                adjusted = _diff(subset, arm, alpha)
                if raw:
                    rows.append({"family": label, "segment": str(value), "arm": arm, **raw,
                                 "adj_lower": adjusted["lower"], "adj_upper": adjusted["upper"],
                                 "sparse": min(raw["n_arm"], raw["n_control"]) < spec.min_arm_n})
    scaled = StandardScaler().fit(main[list(spec.features)])
    km = KMeans(n_clusters=6, n_init=10, random_state=spec.seed).fit(scaled.transform(main[list(spec.features)]))
    labels = km.labels_
    centers = pd.DataFrame(scaled.inverse_transform(km.cluster_centers_), columns=list(spec.features))
    clusters = []
    for cluster in range(6):
        subset = main[labels == cluster]
        clusters.append({"cluster": cluster + 1, "users": len(subset),
                         "profile": {name: float(centers.loc[cluster, name]) for name in
                                     ("active_days_7d", "orders_28d", "coupon_order_share_28d", "order_recency_days",
                                      "subtotal_median_90d")},
                         "effects": {str(arm): _diff(subset, arm, 0.05) for arm in arms}})
    return {"rules": rows, "family_size": family, "adjusted_alpha": alpha, "clusters": clusters,
            "cluster_rows": len(main), "note": "Exploratory. Bonferroni limits cover every segment and arm."}
