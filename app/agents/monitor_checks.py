"""Monitor · the stage 9 checks of 09_monitor.md, read from the saved tables of the round.

Reference (training) users: the first coupon experiment's train split, as in monitor.monitor. Monitoring users:
the simulated production weeks (week<w>_*.parquet). Every outcome is read only if its label is mature at the read
date (the last cohort's primary read). Predicted effects come from the candidate policy's model.

Data: feature drift (PSI, KS, user mix) and label maturity. Treatment: coupon mix against the online test's
candidate arm, holdout and exploration shares, overlap. Effect: coupon effects from random users (exploration and
holdout) against the first experiment, per arm and per stratum. Policy: target variables against the online test,
coupon mix per stratum, and whether new users fall in sparse areas of the training data. Ported from
work/web_report_markdown_20261128/run003/work/monitor_checks.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, norm

from app.agents.contracts import RoundSpec
from app.agents.diagnose import support
from app.agents.policy import CandidatePolicy
from app.agents.record import read_frame, table_file

Z95 = float(norm.ppf(0.975))
PRIMARY = "order_and_reorder_30d"
LIFECYCLES = ("new", "active", "dormant")


def _read(data: Path, name: str) -> pd.DataFrame:
    return read_frame(data / table_file(name))


def diff(a, b, z: float = Z95) -> dict | None:
    """Mean of a minus mean of b, Welch standard error."""
    a, b = pd.Series(a).dropna().astype(float), pd.Series(b).dropna().astype(float)
    if len(a) < 2 or len(b) < 2:
        return None
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    e = float(a.mean() - b.mean())
    return {"a": float(a.mean()), "b": float(b.mean()), "effect": e, "se": se, "lower": e - z * se,
            "upper": e + z * se, "n_a": int(len(a)), "n_b": int(len(b))}


def change(new: dict | None, old: dict | None, z: float = Z95) -> dict | None:
    if not new or not old:
        return None
    e, se = new["effect"] - old["effect"], float(np.hypot(new["se"], old["se"]))
    return {"effect": e, "se": se, "lower": e - z * se, "upper": e + z * se}


def psi(now, ref) -> float:
    now, ref = np.maximum(np.asarray(now, float), 1e-6), np.maximum(np.asarray(ref, float), 1e-6)
    return float(((now - ref) * np.log(now / ref)).sum())


def shares(values: pd.Series, levels) -> pd.Series:
    return values.value_counts(normalize=True).reindex(list(levels), fill_value=0.0)


def stratum_order(strata) -> list[str]:
    """Strata "<threshold>:<lifecycle>" by lifecycle, then threshold."""
    return sorted(set(strata), key=lambda s: (s.split(":")[1], int(s.split(":")[0])))


def outcome_hours(spec: RoundSpec, name: str, default: int) -> int:
    return next((o.end_hours for o in spec.online.outcomes if o.name == name), default)


# Loading ------------------------------------------------------------------------------------------

def _load(data: Path, spec: RoundSpec):
    train = _read(data, "train")
    first = (_read(data, "first_assignments")[["user_id", "stratum", "action"]]
             .merge(_read(data, "first_outcomes")[["user_id", PRIMARY]], on="user_id")
             .merge(_read(data, "first_snapshot").drop(columns="stratum"), on="user_id"))
    weeks = []
    for w in range(1, spec.monitoring_weeks + 1):
        frame = (_read(data, f"week{w}_assignments")
                 .merge(_read(data, f"week{w}_snapshot").drop(columns="stratum"), on="user_id")
                 .merge(_read(data, f"week{w}_outcomes"), on="user_id")
                 .merge(_read(data, f"week{w}_delivery")[["user_id", "cost", "delivered", "actual_action"]],
                        on="user_id"))
        frame["week"] = w
        weeks.append(frame)
    monitoring = pd.concat(weeks, ignore_index=True)
    online = (_read(data, "online_assignments")[["user_id", "stratum", "treatment_uplift", "action", "assigned_time"]]
              .merge(_read(data, "online_outcomes"), on="user_id")
              .merge(_read(data, "online_snapshot").drop(columns="stratum"), on="user_id"))
    online["group"] = online["treatment_uplift"]
    return train, first, monitoring, online


# Data ---------------------------------------------------------------------------------------------

def data_checks(train: pd.DataFrame, mon: pd.DataFrame, spec: RoundSpec, weeks: list[int], strata: list[str]) -> dict:
    _, pooled = support(train, mon, spec.features)
    weekly = {w: support(train, mon[mon.week.eq(w)], spec.features)[1] for w in weeks}
    features = []
    for f in spec.features:
        top = max(weeks, key=lambda w: weekly[w]["feature_psi"][f])
        features.append({"feature": f, "train_mean": float(train[f].mean()), "monitor_mean": float(mon[f].mean()),
                         "psi": pooled["feature_psi"][f], "max_week_psi": weekly[top]["feature_psi"][f],
                         "max_week": top, "ks": float(ks_2samp(train[f], mon[f]).statistic)})

    def mix(column: str, levels) -> dict:
        ref = shares(train[column], levels)
        return {"train": shares(train[column], levels).to_dict(), "monitor": shares(mon[column], levels).to_dict(),
                "psi": psi(shares(mon[column], levels), ref),
                "max_week_psi": max(psi(shares(mon.loc[mon.week.eq(w), column], levels), ref) for w in weeks)}

    return {"features": features, "outside_share": pooled["outside_share"],
            "weekly_psi": {str(w): weekly[w]["feature_psi"] for w in weeks},
            "weekly_outside": {str(w): weekly[w]["outside_share"] for w in weeks},
            "structure": {"lifecycle": mix("lifecycle", LIFECYCLES), "stratum": mix("stratum", strata)}}


def label_checks(mon: pd.DataFrame, spec: RoundSpec, weeks: list[int], cut: dict, read_at: pd.Timestamp) -> list[dict]:
    lag = pd.Timedelta(hours=spec.label_lag_hours)
    long90 = pd.Timedelta(hours=outcome_hours(spec, "post_campaign_order_rate_31_90d", 97 * 24))
    rows = []
    for w in weeks:
        x = mon[mon.week.eq(w)]
        post90 = cut[w] + long90 + lag
        rows.append({"week": w, "cutoff": cut[w].isoformat(), "users": int(len(x)),
                     "primary_mature_at": x.primary_available_time.max().isoformat(),
                     "primary_share": float((x.primary_available_time <= read_at).mean()),
                     "post60_mature_at": x.long_available_time.max().isoformat(),
                     "post60_share": float((x.long_available_time <= read_at).mean()),
                     "post90_mature_at": post90.isoformat(), "post90_share": float(post90 <= read_at)})
    return rows


# Treatment ----------------------------------------------------------------------------------------

def treatment_checks(mon: pd.DataFrame, online: pd.DataFrame, spec: RoundSpec, weeks: list[int],
                     strata: list[str]) -> tuple[dict, dict]:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict

    arms = range(len(spec.actions))
    base = shares(online.loc[online.group.eq(1), "action"], arms)
    rows = []
    for w in weeks:
        x = mon[mon.week.eq(w)]
        served = shares(x.loc[x.group.eq(1), "action"], arms)
        explored = shares(x.loc[x.group.eq(-2), "action"], arms)
        rows.append({"week": w, "mix": served.tolist(), "psi": psi(served, base),
                     "holdout_share": float(x.group.eq(-1).mean()), "exploration_share": float(x.group.eq(-2).mean()),
                     "exploration_min": float(explored.min())})
    pooled = shares(mon.loc[mon.group.eq(1), "action"], arms)
    treatment = {"baseline_mix": base.tolist(), "baseline_users": int(online.group.eq(1).sum()), "weeks": rows,
                 "pooled_mix": pooled.tolist(), "pooled_psi": psi(pooled, base)}

    by_stratum = []
    for s in strata:
        x = mon[mon.stratum.eq(s)]
        by_stratum.append({"stratum": s, "users": int(len(x)),
                           "served_coupon": int((x.group.eq(1) & x.action.gt(0)).sum()),
                           "random_control": int((x.group.eq(-1) | (x.group.eq(-2) & x.action.eq(0))).sum()),
                           "explored": [int((x.group.eq(-2) & x.action.eq(a)).sum()) for a in arms if a > 0]})
    # Propensity overlap: P(served a coupon | X) against random no-coupon users, balanced class weights so 0.5 means
    # no information; each user scored out of fold (5 folds).
    pool = mon[(mon.group.eq(1) & mon.action.gt(0)) | mon.group.eq(-1) | (mon.group.eq(-2) & mon.action.eq(0))]
    t = pool.group.eq(1).astype(int).to_numpy()
    overlap = {"strata": by_stratum, "min_n": spec.min_arm_n, "treated": int(t.sum()), "control": int((1 - t).sum())}
    if t.sum() >= 10 and (1 - t).sum() >= 10:
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced",
                                               random_state=spec.seed)
        score = cross_val_predict(model, pool[list(spec.features)], t, cv=5, method="predict_proba")[:, 1]
        edges = np.linspace(0, 1, 21)
        top = spec.monitor.propensity_extreme
        overlap.update(auc=float(roc_auc_score(t, score)), extreme=top,
                       treated_above=float((score[t == 1] > top).mean()),
                       treated_above_users=int((score[t == 1] > top).sum()),
                       control_below=float((score[t == 0] < 1 - top).mean()),
                       hist={"edges": edges.tolist(), "treated": np.histogram(score[t == 1], edges)[0].tolist(),
                             "control": np.histogram(score[t == 0], edges)[0].tolist()})
    return treatment, overlap


# Effect -------------------------------------------------------------------------------------------

def effect_checks(first: pd.DataFrame, mon: pd.DataFrame, models, candidate: CandidatePolicy, spec: RoundSpec,
                  strata: list[str]) -> dict:
    coupons = range(1, len(spec.actions))
    random = mon[mon.group.eq(-2) | mon.group.eq(-1)].copy()
    random["arm"] = np.where(random.group.eq(-1), 0, random.action)
    first = first.assign(arm=first["action"])
    _, pred_first = models.predict(first, candidate.model)
    _, pred_mon = models.predict(random, candidate.model)
    z_arm = float(norm.ppf(1 - 0.05 / (2 * len(coupons))))
    level = diff(random.loc[random.arm.eq(0), PRIMARY], first.loc[first.arm.eq(0), PRIMARY], z_arm)
    out = {"z_arm": z_arm, "level": {"first": float(first.loc[first.arm.eq(0), PRIMARY].mean()),
                                     "monitor": float(random.loc[random.arm.eq(0), PRIMARY].mean()), "diff": level},
           "arms": []}
    for a in coupons:
        f0 = diff(first.loc[first.arm.eq(a), PRIMARY], first.loc[first.arm.eq(0), PRIMARY])
        m0 = diff(random.loc[random.arm.eq(a), PRIMARY], random.loc[random.arm.eq(0), PRIMARY])
        out["arms"].append({"arm": a, "first": f0, "monitor": m0, "change": change(m0, f0, z_arm),
                            "pred_first": float(pred_first[:, a].mean()), "pred_monitor": float(pred_mon[:, a].mean())})
    cells = len(coupons) * len(strata)
    z_seg = float(norm.ppf(1 - 0.05 / (2 * cells)))
    segments = []
    for s in strata:
        fa, fm = first[first.stratum.eq(s)], random[random.stratum.eq(s)]
        rows = random.stratum.eq(s).to_numpy()
        row = {"stratum": s, "cells": []}
        for a in coupons:
            f0 = diff(fa.loc[fa.arm.eq(a), PRIMARY], fa.loc[fa.arm.eq(0), PRIMARY])
            m0 = diff(fm.loc[fm.arm.eq(a), PRIMARY], fm.loc[fm.arm.eq(0), PRIMARY])
            row["cells"].append({"arm": a, "first": f0, "monitor": m0, "change": change(m0, f0, z_seg),
                                 "pred_monitor": float(pred_mon[rows, a].mean()) if rows.any() else None})
        segments.append(row)
    out.update(segments=segments, z_seg=z_seg, cells=cells,
               first_users={"control": int(first.arm.eq(0).sum()), "coupon": int(first.arm.gt(0).sum())},
               monitor_users={"control": int(random.arm.eq(0).sum()), "coupon": int(random.arm.gt(0).sum())})
    return out


# Policy -------------------------------------------------------------------------------------------

def _orders(data: Path, prefix: str, users: pd.DataFrame) -> pd.DataFrame:
    o = _read(data, f"{prefix}_orders").merge(users[["user_id", "assigned_time"]], on="user_id")
    o["day"] = (o["order_placed_time"] - o["assigned_time"]).dt.total_seconds() / 86400
    o["done"] = o["order_status"].eq("completed").astype(int)
    o["canceled"] = o["is_canceled"].astype(int)
    o["refunded"] = (o["refund_status"].isin(["partial", "full"]) & o["done"].eq(1)).astype(int)
    o["contribution"] = (o["platform_revenue_before_discounts"] - o["variable_order_cost"]
                         - o["platform_funded_coupon_cost"])
    o["one"] = 1
    return o


def _per_user(users: pd.DataFrame, orders: pd.DataFrame, primary_days: float) -> pd.DataFrame:
    """Per user: orders, cancellations and refunds on days 0–7; contribution and coupon cost to the primary read."""
    u = users.set_index("user_id")
    first_week = orders[(orders.day >= 0) & (orders.day < 7)].groupby("user_id")[["canceled", "one", "refunded", "done"]].sum()
    window = orders[(orders.day >= 0) & (orders.day < primary_days)].groupby("user_id")[
        ["contribution", "platform_funded_coupon_cost"]].sum()
    u = u.join(first_week).join(window)
    columns = ["canceled", "one", "refunded", "done", "contribution", "platform_funded_coupon_cost"]
    u[columns] = u[columns].fillna(0.0)
    u["coupon_cost"] = u["platform_funded_coupon_cost"]
    u["tickets_k"] = 1000 * u["manual_tickets"]
    return u


def _ratio(u: pd.DataFrame, num: str, den: str) -> dict | None:
    """Ratio of sums, policy (group 1) minus holdout (group −1), with the user-level linearized SE."""
    parts = {}
    for g in (1, -1):
        x = u[u.group.eq(g)]
        if len(x) < 2 or x[den].sum() <= 0:
            return None
        r = x[num].sum() / x[den].sum()
        z = (x[num] - r * x[den]) / x[den].mean()
        parts[g] = (float(r), float(z.var(ddof=1) / len(z)))
    e, se = parts[1][0] - parts[-1][0], float(np.sqrt(parts[1][1] + parts[-1][1]))
    return {"a": parts[1][0], "b": parts[-1][0], "effect": e, "se": se, "lower": e - Z95 * se, "upper": e + Z95 * se}


def _per_cost(s: pd.DataFrame, h: pd.DataFrame, top: str, bottom: str) -> dict | None:
    """(mean top, policy − holdout) ÷ (mean bottom, policy − holdout), linearized by user."""
    b = s[bottom].mean() - h[bottom].mean()
    if not np.isfinite(b) or b == 0:
        return None
    r = (s[top].mean() - h[top].mean()) / b
    v = (((s[top] - r * s[bottom]) / b).var(ddof=1) / len(s) + ((h[top] - r * h[bottom]) / b).var(ddof=1) / len(h))
    se = float(np.sqrt(v))
    return {"effect": float(r), "se": se, "lower": float(r - Z95 * se), "upper": float(r + Z95 * se)}


TARGETS = (  # (outcome, category, better, kind, column(s))
    ("order_and_reorder_rate_30d", "Primary", "higher", "mean", PRIMARY),
    ("post_campaign_order_rate_31_60d", "Guardrail", "higher", "mean", "ordered_31_60d"),
    ("cancellation_rate_7d", "Guardrail", "lower", "ratio", ("canceled", "one")),
    ("refund_rate_7d", "Guardrail", "lower", "ratio", ("refunded", "done")),
    ("average_profit_per_user", "Guardrail", "higher", "mean", "contribution"),
    ("manual_support_ticket_volume", "Guardrail", "lower", "mean", "tickets_k"),
    ("post_campaign_order_rate_31_90d", "Long-term", "higher", "mean", "ordered_31_90d"),
)


def policy_checks(data: Path, mon: pd.DataFrame, online: pd.DataFrame, spec: RoundSpec, weeks: list[int],
                  cut: dict, read_at: pd.Timestamp) -> dict:
    primary_days = outcome_hours(spec, "order_and_reorder_rate_30d", spec.primary_hours) / 24
    long90 = pd.Timedelta(hours=outcome_hours(spec, "post_campaign_order_rate_31_90d", 97 * 24) + spec.label_lag_hours)
    # Per week: a user ID can recur across weeks, and each week's orders belong to that week's cohort.
    mon_u = pd.concat([_per_user(mon[mon.week.eq(w)], _orders(data, f"week{w}", mon[mon.week.eq(w)]), primary_days)
                       for w in weeks])
    on_u = _per_user(online, _orders(data, "online", online), primary_days)
    mon_u["ordered_31_60d"] = mon_u["ordered_31_60d"].where(mon_u["long_available_time"] <= read_at)
    mature90 = mon_u["week"].map({w: cut[w] + long90 <= read_at for w in weeks}).astype(bool)
    mon_u["ordered_31_90d"] = mon_u["ordered_31_90d"].where(mature90)
    mon_u = mon_u[mon_u["primary_available_time"] <= read_at]
    rows = []
    for name, category, better, kind, column in TARGETS:
        row = {"name": name, "category": category, "better": better}
        for tag, u in (("online", on_u), ("monitor", mon_u)):
            if kind == "ratio":
                row[tag] = _ratio(u, *column)
            else:
                x = u[u.group.isin([1, -1])].dropna(subset=[column])
                row[tag] = diff(x.loc[x.group.eq(1), column], x.loc[x.group.eq(-1), column]) if len(x) else None
        row["change"] = change(row["monitor"], row["online"])
        rows.append(row)
    extra = {}
    for tag, u in (("online", on_u), ("monitor", mon_u)):
        x = u[u.group.isin([1, -1])]
        s, h = x[x.group.eq(1)], x[x.group.eq(-1)]
        extra[tag] = {"coupon_cost": diff(s.coupon_cost, h.coupon_cost),
                      "iroi": _per_cost(s, h, "contribution", "coupon_cost"),
                      "cpio": _per_cost(s, h, "coupon_cost", PRIMARY)}
    extra["change"] = {k: change(extra["monitor"][k], extra["online"][k]) for k in ("coupon_cost", "iroi", "cpio")}
    post60 = [w for w in weeks if mon.loc[mon.week.eq(w), "long_available_time"].max() <= read_at]
    return {"targets": rows, "extra": extra, "weeks_post60": post60,
            "weeks_post90": [w for w in weeks if cut[w] + long90 <= read_at],
            "users": {"online": int(on_u.group.eq(1).sum()), "online_holdout": int(on_u.group.eq(-1).sum()),
                      "monitor": int(mon_u.group.eq(1).sum()), "monitor_holdout": int(mon_u.group.eq(-1).sum())}}


def segment_mix(mon: pd.DataFrame, online: pd.DataFrame, spec: RoundSpec, strata: list[str]) -> list[dict]:
    arms = range(len(spec.actions))
    on_c, mon_c = online[online.group.eq(1)], mon[mon.group.eq(1)]
    rows = []
    for s in strata:
        b = shares(on_c.loc[on_c.stratum.eq(s), "action"], arms)
        m = shares(mon_c.loc[mon_c.stratum.eq(s), "action"], arms)
        rows.append({"stratum": s, "online": b.tolist(), "monitor": m.tolist(), "psi": psi(m, b),
                     "n_online": int(on_c.stratum.eq(s).sum()), "n_monitor": int(mon_c.stratum.eq(s).sum()),
                     "max_abs_change": float((m - b).abs().max())})
    return rows


def new_user_overlap(train: pd.DataFrame, mon: pd.DataFrame, spec: RoundSpec, weeks: list[int],
                     strata: list[str]) -> tuple[dict, np.ndarray]:
    """Outside the training range; in a sparse area (distance to the k-th nearest training user, on training
    percentiles, above the training users' own quantile); a domain classifier's AUC. Returns the sparse mask too."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    from sklearn.neighbors import NearestNeighbors

    cfg, features = spec.monitor, list(spec.features)
    ref = train[features].to_numpy(float)
    ordered = np.sort(ref, axis=0)

    def percentiles(x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.searchsorted(ordered[:, j], x[:, j], side="right") / len(ref)
                                for j in range(ref.shape[1])])

    k = cfg.sparse_neighbors
    ref_q, mon_q = percentiles(ref), percentiles(mon[features].to_numpy(float))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(ref_q)
    d_ref = nn.kneighbors(ref_q)[0][:, k]            # the first neighbour is the point itself
    d_mon = nn.kneighbors(mon_q, n_neighbors=k)[0][:, k - 1]
    threshold = float(np.quantile(d_ref, cfg.sparse_quantile))
    sparse = d_mon > threshold
    outside, _ = support(train, mon, spec.features)
    rng = np.random.default_rng(spec.seed + 400)
    pick = rng.choice(len(mon), size=min(len(train), len(mon)), replace=False)
    x = np.vstack([ref, mon[features].to_numpy(float)[pick]])
    y = np.r_[np.zeros(len(ref)), np.ones(len(pick))]
    scaled = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1)
    logistic = cross_val_predict(LogisticRegression(max_iter=2000), scaled, y, cv=5, method="predict_proba")[:, 1]
    boosting = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                                random_state=spec.seed), x, y, cv=5,
                                 method="predict_proba")[:, 1]
    served = (mon.group.eq(1) & mon.action.gt(0)).to_numpy()
    rows = []
    for s in strata:
        in_s = mon.stratum.eq(s).to_numpy()
        coupon = in_s & served
        rows.append({"stratum": s, "users": int(in_s.sum()), "sparse": float(sparse[in_s].mean()),
                     "outside": float(outside[in_s].mean()),
                     "served_coupon": int(coupon.sum()), "served_coupon_sparse_users": int((coupon & sparse).sum()),
                     "served_coupon_sparse": float(sparse[coupon].mean()) if coupon.any() else None})
    return {"k": k, "threshold_quantile": cfg.sparse_quantile, "threshold": threshold,
            "sparse_share": float(sparse.mean()), "outside_share": float(outside.mean()),
            "outside_users": int(outside.sum()), "users": int(len(mon)),
            "weekly_sparse": {str(w): float(sparse[mon.week.eq(w).to_numpy()].mean()) for w in weeks},
            "domain_auc_logistic": float(roc_auc_score(y, logistic)),
            "domain_auc_boosting": float(roc_auc_score(y, boosting)), "strata": rows}, sparse


def extreme_effects(train: pd.DataFrame, mon: pd.DataFrame, models, candidate: CandidatePolicy,
                    spec: RoundSpec) -> dict:
    """Predicted effect of each served user's chosen coupon against the training users' best predicted effect."""
    _, pred_train = models.predict(train, candidate.model)
    cap = float(np.quantile(pred_train[:, 1:].max(axis=1), spec.monitor.extreme_effect_quantile))
    served = mon[mon.group.eq(1) & mon.action.gt(0)].reset_index(drop=True)
    if served.empty:
        return {"cap": cap, "served": 0, "above": 0, "share_above": 0.0}
    _, pred = models.predict(served, candidate.model)
    chosen = pred[np.arange(len(served)), served.action.to_numpy(int)]
    above = chosen > cap
    top = len(spec.actions) - 1
    return {"cap": cap, "quantile": spec.monitor.extreme_effect_quantile, "served": int(len(served)),
            "above": int(above.sum()), "share_above": float(above.mean()), "max_chosen": float(chosen.max()),
            "above_top_coupon": int((above & served.action.eq(top).to_numpy()).sum()),
            "median_chosen": float(np.median(chosen))}


# Entry point --------------------------------------------------------------------------------------

def analyze(data: Path, spec: RoundSpec, models, candidate: CandidatePolicy, read_at: pd.Timestamp) -> dict:
    """Every value of the stage 9 page except the alert log, from the tables saved in the data folder."""
    train, first, mon, online = _load(data, spec)
    weeks = list(range(1, spec.monitoring_weeks + 1))
    cut = {w: mon.loc[mon.week.eq(w), "assigned_time"].iloc[0] for w in weeks}
    strata = stratum_order(train["stratum"])
    treatment, overlap = treatment_checks(mon, online, spec, weeks, strata)
    new_users, _ = new_user_overlap(train, mon, spec, weeks, strata)
    return {"read_at": read_at.isoformat(), "reference_users": int(len(train)), "monitoring_users": int(len(mon)),
            "weeks": weeks, "cutoffs": {str(w): cut[w].isoformat() for w in weeks}, "strata": strata,
            "served_share": float(mon.group.eq(1).mean()), "holdout_share": float(mon.group.eq(-1).mean()),
            "exploration_share": float(mon.group.eq(-2).mean()),
            "online_assigned": online["assigned_time"].min().isoformat(),
            "first_users": int(len(first)),
            "data": data_checks(train, mon, spec, weeks, strata), "labels": label_checks(mon, spec, weeks, cut, read_at),
            "treatment": treatment, "overlap": overlap,
            "effect": effect_checks(first, mon, models, candidate, spec, strata),
            "policy": policy_checks(data, mon, online, spec, weeks, cut, read_at),
            "segment_mix": segment_mix(mon, online, spec, strata),
            "new_user_overlap": new_users, "extreme_effect": extreme_effects(train, mon, models, candidate, spec)}


# Alert log ----------------------------------------------------------------------------------------

def harmful(stat: dict | None, better: str) -> bool:
    """True when the change interval lies wholly on the harmful side."""
    if not stat:
        return False
    return stat["upper"] < 0 if better == "higher" else stat["lower"] > 0


def alert_log(checks: dict, weekly: dict, spec: RoundSpec) -> list[dict]:
    """One row per monitor of the page: tab, monitor, threshold, value, status (ok, watch, alert), action.

    "alert" rows are the rollback and drift rules; "watch" rows ask for a review or more data.
    """
    cfg = spec.monitor
    data, treatment, overlap = checks["data"], checks["treatment"], checks["overlap"]
    effect, policy, new = checks["effect"], checks["policy"], checks["new_user_overlap"]
    max_psi = max(f["max_week_psi"] for f in data["features"])
    max_ks = max(f["ks"] for f in data["features"])
    holdout = [w["holdout_share"] for w in treatment["weeks"]]
    explore = min(w["exploration_min"] for w in treatment["weeks"])
    planned = min(a.probability for a in spec.actions)
    thin = [s["stratum"] for s in overlap["strata"] if min(s["explored"]) < spec.min_arm_n]
    arm_moves = sum(1 for a in effect["arms"] if a["change"] and (a["change"]["lower"] > 0 or a["change"]["upper"] < 0))
    cell_moves = sum(1 for s in effect["segments"] for c in s["cells"]
                     if c["change"] and (c["change"]["lower"] > 0 or c["change"]["upper"] < 0))
    last = weekly["weeks"][-1]
    lift, long = last["effect"].get("cumulative_lift"), last["policy"].get("cumulative_long")
    targets = [t for t in policy["targets"] if t["change"]]
    harmed = [t["name"] for t in targets if harmful(t["change"], t["better"])]
    primary = next((t for t in policy["targets"] if t["name"] == "order_and_reorder_rate_30d"), None)
    # Cost per extra outcome divides by a lift: it is unstable when either lift interval (online test or monitoring)
    # reaches zero.
    cpio_unstable = not primary or any(not lift or lift["lower"] <= 0 for lift in (primary["monitor"], primary["online"]))
    max_mix = max((s["psi"] for s in checks["segment_mix"]), default=0.0)
    sparse_rows = [s for s in new["strata"] if max(s["sparse"], s["served_coupon_sparse"] or 0) > cfg.max_sparse_share]
    mature_only = all(row["primary_share"] == 1 for row in checks["labels"])

    def row(tab, monitor, threshold, value, status, action):
        return {"tab": tab, "monitor": monitor, "threshold": threshold, "value": value, "status": status,
                "action": action}

    return [
        row("Data", "Outside the training range", f"> {spec.max_ood:.0%} of users",
            f"{new['outside_share']:.3%}", "alert" if new["outside_share"] > spec.max_ood else "ok",
            "Fall back to the default for those users (step 1)"),
        row("Data", "Feature PSI", f"> {spec.max_psi:g} (watch above {cfg.psi_watch:g})", f"Largest {max_psi:.4f}",
            "alert" if max_psi > spec.max_psi else "watch" if max_psi > cfg.psi_watch else "ok", "Investigate drift"),
        row("Data", "KS distance", f"> {cfg.max_ks:g}", f"Largest {max_ks:.3f}",
            "watch" if max_ks > cfg.max_ks else "ok", "Investigate drift"),
        row("Data", "Label maturity", "An immature label is read", "None" if mature_only else "Some",
            "ok" if mature_only else "alert", "Mark the outcome pending"),
        row("Treatment", "Coupon-mix PSI against the online test", f"> {cfg.max_mix_psi:g}",
            f"Largest {max(w['psi'] for w in treatment['weeks']):.4f}",
            "alert" if max(w["psi"] for w in treatment["weeks"]) > cfg.max_mix_psi else "ok",
            "Check the policy and its inputs"),
        row("Treatment", "Holdout share", f"{spec.online.holdout_share:.0%} ± {cfg.holdout_tolerance * 100:g} pp",
            f"{min(holdout):.2%} to {max(holdout):.2%}",
            "alert" if any(abs(h - spec.online.holdout_share) > cfg.holdout_tolerance for h in holdout) else "ok",
            "Check assignment"),
        row("Treatment", "Smallest exploration arm", f"< {planned / 2:.1%} (half of {planned:.0%})", f"{explore:.1%}",
            "alert" if explore < planned / 2 else "ok", "Restore exploration probabilities"),
        row("Treatment", "Explored users per stratum and coupon", f"< {spec.min_arm_n}",
            f"{len(thin)} strata below" if thin else "None below", "watch" if thin else "ok",
            "Raise exploration (step 3)"),
        row("Effect", "Coupon-arm effect change", "Adjusted interval excludes 0", f"{arm_moves} of {len(effect['arms'])}",
            "watch" if arm_moves else "ok", "Review the model"),
        row("Effect", "Segment effect change", "Adjusted interval excludes 0", f"{cell_moves} of {effect['cells']}",
            "watch" if cell_moves else "ok", "Human review (step 4)"),
        row("Effect", "Cumulative lift against the holdout",
            f"Adjusted upper bound < −{spec.online.harm_margin * 100:g} pp",
            f"{lift['effect'] * 100:+.2f} pp [{lift['lower'] * 100:+.2f}, {lift['upper'] * 100:+.2f}]".replace("-", "−")
            if lift else "—",
            "alert" if lift and lift["upper"] < -spec.online.harm_margin else "ok", "Pause the ramp and roll back"),
        row("Policy", "Target variables against the online test", "Change interval wholly on the harmful side",
            f"{len(harmed)} of {len(targets)}", "watch" if harmed else "ok", "Review the guardrail"),
        row("Policy", "Cost per extra primary outcome", "Online-test or monitoring lift interval includes 0",
            "Not readable" if cpio_unstable else "Readable", "watch" if cpio_unstable else "ok",
            "Read again with more cohorts"),
        row("Policy", f"Cumulative long-window outcome (days {_long_days(spec)})",
            f"Adjusted upper bound < −{spec.online.long_margin:g}",
            f"{long['effect']:+.3f} [{long['lower']:+.3f}, {long['upper']:+.3f}]".replace("-", "−") if long else "Pending",
            "alert" if long and long["upper"] < -spec.online.long_margin else "ok", "Review the long-term guardrail"),
        row("Policy", "Coupon-mix PSI per stratum", f"> {cfg.max_mix_psi:g}", f"Largest {max_mix:.4f}",
            "watch" if max_mix > cfg.max_mix_psi else "ok", "Check the policy for that stratum"),
        row("Policy", "Users in sparse areas", f"> {cfg.max_sparse_share:.0%} of a stratum or of its coupon users",
            ", ".join(f"{stratum_name(s['stratum'])} {max(s['sparse'], s['served_coupon_sparse'] or 0):.1%}"
                      for s in sparse_rows) or "None", "watch" if sparse_rows else "ok", "Restrict them (step 1)"),
    ]


def _long_days(spec: RoundSpec) -> str:
    start = (spec.long_hours - spec.primary_hours) // 24
    campaign = spec.treatment_hours // 24
    first = spec.primary_hours // 24 - campaign + 1
    return f"{first}–{first + start - 1}"


def stratum_name(stratum: str) -> str:
    threshold, lifecycle = stratum.split(":")
    return f"${threshold}, {lifecycle}"
