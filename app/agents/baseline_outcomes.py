"""The online policy against the baseline strategy of the Prediction baseline tab (stage 8, Tab 4).

Baseline strategy (stage 4, Prediction baseline tab): the top share of first-experiment users by baseline score get
a coupon; the chosen users are cut into equal thirds by score: highest third 5%, middle 15%, lowest 25%.

For every outcome index of the online test (primary, secondary, guardrail, long-term):

1. Baseline strategy, predicted. The tab's method, applied to each outcome: one LightGBM S-Learner g_m(X, T) per
   per-user measure m, 5-fold cross-fitted on the randomized arms of the first experiment.
       strategy value  = share · mean_chosen g_m(X, own coupon) + (1 − share) · observed mean of not-chosen users, arm 0
       no-coupon value = share · mean_chosen g_m(X, 0)          + the same second term
   Ratio outcomes (cancellation, refund, reorder) are the ratio of the predicted sums. 95% interval: bootstrap over
   first-experiment users within each arm, refit and re-predict (model uncertainty only, as in the tab).
2. Baseline strategy, observed. The same formula with the observed means of chosen users who were randomly given
   the strategy's coupon (or no coupon) in each third. Bootstrap interval.
3. Online policy (candidate arm, treatment_uplift = 1) against the no-coupon holdout (−1), with the definitions of
   app/agents/online_outcomes.py (Welch, or ratio of sums linearized by user). Online − observed baseline (shown) and
   online − predicted (stored only) combine both standard errors (different users, so independent); both are
   descriptive gaps, not effects.

Reference: work/web_report_markdown_20261128/run003/work/baseline_vs_online.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from app.agents.contracts import RoundSpec
from app.agents.estimate_baseline import TIER_THREADS
from app.agents.online_outcomes import Z, ratio_difference, welch

FOLDS, PRED_DRAWS, OBS_DRAWS = 5, 200, 1000
TICKET_HOURS = 168               # support tickets are recorded on days 0–7

BINARY = ("order_24h", "ordered", "order_and_reorder_30d", "ordered_31_60d", "ordered_31_90d", "redeemed")
COUNTS = ("canceled", "placed", "refunded", "done", "contribution", "tickets")
MEASURES = BINARY + COUNTS
# name -> (category, kind, measure). kind: mean, ratio (num, den), redeem, churn.
OUTCOMES = (
    ("order_and_reorder_rate_30d", "Primary", "mean", "order_and_reorder_30d"),
    ("order_rate_24h", "Secondary", "mean", "order_24h"),
    ("order_rate_7d", "Secondary", "mean", "ordered"),
    ("coupon_redemption_rate_7d", "Secondary", "redeem", "redeemed"),
    ("30_day_reorder_rate", "Secondary", "ratio", ("order_and_reorder_30d", "ordered")),
    ("30_day_churn_rate", "Secondary", "churn", ("order_and_reorder_30d", "ordered")),
    ("post_campaign_order_rate_31_60d", "Guardrail", "mean", "ordered_31_60d"),
    ("cancellation_rate_7d", "Guardrail", "ratio", ("canceled", "placed")),
    ("refund_rate_7d", "Guardrail", "ratio", ("refunded", "done")),
    ("average_profit_per_user", "Guardrail", "mean", "contribution"),
    ("manual_support_ticket_volume", "Guardrail", "mean", "tickets"),
    ("post_campaign_order_rate_31_90d", "Long-term", "mean", "ordered_31_90d"),
)
OUTCOME_COLUMNS = ("ordered", "order_and_reorder_30d", "ordered_31_60d", "ordered_31_90d")


def end_day(spec: RoundSpec) -> int:
    """Last day of the online test's weekly guardrails: the end of its longest outcome window."""
    hours = max((o.end_hours for o in spec.online.outcomes), default=spec.long_hours)
    return int(np.ceil(hours / 24))


# Per-user measures from the saved tables --------------------------------------------------------

def per_user(data: Path, prefix: str, days: int) -> pd.DataFrame:
    read = lambda name: pd.read_parquet(data / f"{prefix}_{name}.parquet")  # noqa: E731
    a, out, dl = read("assignments"), read("outcomes"), read("delivery")
    o = read("orders").merge(a[["user_id", "assigned_time"]], on="user_id")
    t = read("support_tickets").merge(a[["user_id", "assigned_time"]], on="user_id")
    o["day"] = (o["order_placed_time"] - o["assigned_time"]).dt.total_seconds() / 86400
    o["done"] = o["order_status"].eq("completed").astype(int)
    o["canceled"] = o["is_canceled"].astype(int)
    o["refunded"] = (o["refund_status"].isin(["partial", "full"]) & o["done"].eq(1)).astype(int)
    o["contribution"] = (o["platform_revenue_before_discounts"] - o["variable_order_cost"]
                         - o["platform_funded_coupon_cost"])
    o["placed"] = 1
    users = a.set_index("user_id")[["group", "action"]]
    whole = o[(o["day"] >= 0) & (o["day"] < days)]
    users = users.join(whole.groupby("user_id")[["canceled", "placed", "refunded", "done", "contribution"]].sum())
    first_day = o[(o["day"] >= 0) & (o["day"] < 1) & o["done"].eq(1)]
    users["order_24h"] = users.index.isin(first_day["user_id"]).astype(float)
    t = t[t["handled_by_human"]]
    hours = (t["ticket_opened_time"] - t["assigned_time"]).dt.total_seconds() / 3600
    users["tickets"] = t[(hours >= 0) & (hours < TICKET_HOURS)].groupby("user_id").size() * 1000.0
    users = users.join(out.set_index("user_id")[list(OUTCOME_COLUMNS)])
    users = users.join(dl.set_index("user_id")[["redeemed", "cost"]])
    users["redeemed"] = users["redeemed"].astype(float)
    return users.fillna({c: 0.0 for c in (*COUNTS, "cost")})


# Outcome values from per-user means -------------------------------------------------------------

def value(kind: str, measure, means: dict[str, float]) -> float | None:
    if kind == "mean":
        return float(means[measure])
    if kind == "redeem":
        return None if means.get("redeem_rate") is None else float(means["redeem_rate"])
    num, den = measure
    ratio = float(means[num] / means[den])
    return 1 - ratio if kind == "churn" else ratio


def lift(kind: str, measure, strategy: dict, none: dict) -> float | None:
    return None if kind == "redeem" else value(kind, measure, strategy) - value(kind, measure, none)


def _mix(own: dict, none: dict, rest: dict, share: float) -> tuple[dict, dict]:
    strategy = {m: share * own[m] + (1 - share) * rest[m] for m in own if m != "redeemed"}
    base = {m: share * none[m] + (1 - share) * rest[m] for m in none if m != "redeemed"}
    strategy["redeem_rate"] = own["redeemed"]
    return strategy, base


def _values(strategy: dict, base: dict) -> dict:
    return {name: (value(kind, m, strategy), lift(kind, m, strategy, base)) for name, _, kind, m in OUTCOMES}


# Baseline strategy, predicted -------------------------------------------------------------------

def _fit_predict(train: pd.DataFrame, chosen: pd.DataFrame, features: list[str], measure: str,
                 seed: int) -> tuple[np.ndarray, np.ndarray]:
    from app.agents.estimate_models import TREE
    from app.causal.learners import _clf, _reg

    rows = train if measure != "redeemed" else train[train["group"].gt(0)]
    x = rows[features].assign(action=rows["group"].to_numpy())
    y = rows[measure].to_numpy(float)
    params = {**TREE, "n_jobs": 1}
    if measure in BINARY:
        model = _clf(seed, params).fit(x, y.astype(int))
        predict = lambda arm: model.predict_proba(chosen[features].assign(action=arm))[:, 1]  # noqa: E731
    else:
        model = _reg(seed, params).fit(x, y)
        predict = lambda arm: model.predict(chosen[features].assign(action=arm))  # noqa: E731
    return predict(chosen["arm"].to_numpy()), predict(0)


def _cross_fitted(randomized: pd.DataFrame, chosen: pd.DataFrame, features: list[str], fold_of: pd.Series,
                  seed: int) -> tuple[dict, dict]:
    """Each chosen user scored by fold models that did not see them; users outside the experiment get the average."""
    train_fold = fold_of.loc[randomized["user_id"]].to_numpy()
    score_fold = fold_of.reindex(chosen["user_id"]).to_numpy()

    def one(measure: str) -> tuple[str, float, float]:
        own, none = np.zeros(len(chosen)), np.zeros(len(chosen))
        avg_own, avg_none = np.zeros(len(chosen)), np.zeros(len(chosen))
        for k in range(FOLDS):
            a, b = _fit_predict(randomized[train_fold != k], chosen, features, measure, seed + k)
            rows = score_fold == k
            own[rows], none[rows] = a[rows], b[rows]
            avg_own += a / FOLDS
            avg_none += b / FOLDS
        outside = np.isnan(score_fold)
        own[outside], none[outside] = avg_own[outside], avg_none[outside]
        return measure, float(own.mean()), float(none.mean())

    results = Parallel(n_jobs=TIER_THREADS, prefer="threads")(delayed(one)(m) for m in MEASURES)
    return {m: a for m, a, _ in results}, {m: b for m, _, b in results}


def _predicted_draw(sample: pd.DataFrame, chosen: pd.DataFrame, features: list[str], not_chosen: set,
                    share: float, seed: int) -> dict:
    rest_rows = sample[sample["user_id"].isin(not_chosen) & sample["group"].eq(0)]
    rest = {m: float(rest_rows[m].mean()) for m in MEASURES}
    own, none = {}, {}
    for m in MEASURES:
        a, b = _fit_predict(sample, chosen, features, m, seed)
        own[m], none[m] = float(a.mean()), float(b.mean())
    return _values(*_mix(own, none, rest, share))


# Baseline strategy, observed in the randomized arms ---------------------------------------------

def _observed(exp: pd.DataFrame, tiers: list[int], share: float) -> tuple[dict, dict]:
    chosen = sum(tiers)
    own, none = {m: 0.0 for m in MEASURES}, {m: 0.0 for m in MEASURES}
    for i, users in enumerate(tiers):
        arm = i + 1
        same = exp[exp["tier"].eq(i) & exp["group"].eq(arm)]
        zero = exp[exp["tier"].eq(i) & exp["group"].eq(0)]
        for m in MEASURES:
            own[m] += users / chosen * same[m].mean()
            none[m] += users / chosen * (zero[m].mean() if m != "redeemed" else 0.0)
    rest_rows = exp[exp["tier"].isna() & exp["group"].eq(0)]
    return _mix(own, none, {m: rest_rows[m].mean() for m in MEASURES}, share)


def _interval(draws: list[dict], name: str, part: int) -> list[float] | None:
    xs = [d[name][part] for d in draws if d[name][part] is not None and np.isfinite(d[name][part])]
    return [float(np.quantile(xs, 0.025)), float(np.quantile(xs, 0.975))] if len(xs) > 1 else None


def _se(draws: list[dict], name: str, part: int) -> float | None:
    xs = [d[name][part] for d in draws if d[name][part] is not None and np.isfinite(d[name][part])]
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else None


def baseline(data: Path, spec: RoundSpec, draws: int = PRED_DRAWS, observed_draws: int = OBS_DRAWS) -> dict:
    """The baseline strategy's value for every outcome index, predicted and observed (stage 4)."""
    features = list(spec.features)
    days = end_day(spec)
    seed = spec.seed + 31
    first = per_user(data, "first", days)
    randomized = pd.concat([pd.read_parquet(data / f"{n}.parquet") for n in ("train", "validation", "test")],
                           ignore_index=True)
    extra = [m for m in MEASURES if m not in (*OUTCOME_COLUMNS, "redeemed")]
    randomized = randomized.drop(columns=[c for c in extra if c in randomized]).merge(
        first[extra], left_on="user_id", right_index=True, how="left")
    randomized["redeemed"] = randomized["redeemed"].astype(float)
    if not randomized["group"].between(0, len(spec.actions) - 1).all():
        raise ValueError("The model splits hold a user outside the randomized coupon arms.")
    scores = pd.read_parquet(data / "baseline_scores.parquet")
    snapshot = pd.read_parquet(data / "first_snapshot.parquet")
    total = len(scores)
    chosen = (scores[scores["baseline_chosen"]].sort_values(["score", "user_id"], ascending=[False, True])
              .reset_index(drop=True))
    arms = len(spec.actions) - 1
    chosen["tier"] = np.concatenate([np.full(len(p), i) for i, p in enumerate(np.array_split(chosen.index, arms))])
    chosen["arm"] = chosen["tier"] + 1
    chosen = chosen.merge(snapshot[["user_id", *features]], on="user_id", how="left")
    tiers = chosen["tier"].value_counts().sort_index().tolist()
    share = len(chosen) / total
    exp = randomized.merge(chosen[["user_id", "tier"]], on="user_id", how="left")
    not_chosen = set(exp.loc[exp["tier"].isna(), "user_id"])
    rest_rows = exp[exp["tier"].isna() & exp["group"].eq(0)]
    rest = {m: float(rest_rows[m].mean()) for m in MEASURES}

    users = np.sort(randomized["user_id"].to_numpy())
    fold_of = pd.Series(np.random.default_rng(seed).permutation(len(users)) % FOLDS, index=users)
    own, none = _cross_fitted(randomized, chosen, features, fold_of, seed)
    pred_strategy, pred_none = _mix(own, none, rest, share)
    obs_strategy, obs_none = _observed(exp, tiers, share)

    rng = np.random.default_rng(seed + 1)
    by_arm = [randomized.index[randomized["group"].eq(a)].to_numpy() for a in range(arms + 1)]
    samples = [np.concatenate([rng.choice(ix, len(ix)) for ix in by_arm]) for _ in range(draws)]
    pred_draws = Parallel(n_jobs=TIER_THREADS, prefer="threads")(
        delayed(_predicted_draw)(randomized.loc[rows], chosen, features, not_chosen, share, seed + 100 + b)
        for b, rows in enumerate(samples))
    rng = np.random.default_rng(seed + 2)
    cells = list(exp.groupby(["group", exp["tier"].fillna(-1)]).indices.values())
    obs_draws = []
    for _ in range(observed_draws):
        sample = exp.iloc[np.concatenate([rng.choice(ix, len(ix)) for ix in cells])]
        obs_draws.append(_values(*_observed(sample, tiers, share)))

    rows = []
    for name, category, kind, m in OUTCOMES:
        rows.append({"name": name, "category": category, "kind": kind,
                     "predicted": value(kind, m, pred_strategy), "predicted_ci": _interval(pred_draws, name, 0),
                     "predicted_no_coupon": None if kind == "redeem" else value(kind, m, pred_none),
                     "predicted_lift": lift(kind, m, pred_strategy, pred_none),
                     "predicted_lift_ci": _interval(pred_draws, name, 1),
                     "predicted_lift_se": _se(pred_draws, name, 1),
                     "observed": value(kind, m, obs_strategy),
                     "observed_lift": lift(kind, m, obs_strategy, obs_none),
                     "observed_lift_ci": _interval(obs_draws, name, 1),
                     "observed_lift_se": _se(obs_draws, name, 1)})
    cost = float(sum(users / total * exp[exp["tier"].eq(i) & exp["group"].eq(i + 1)]["cost"].mean()
                     for i, users in enumerate(tiers)))
    return {"users": total, "chosen": len(chosen), "share": share, "tiers": tiers,
            "randomized_users": len(randomized), "end_day": days, "ticket_hours": TICKET_HOURS,
            "bootstrap": {"predicted": draws, "observed": observed_draws}, "folds": FOLDS,
            "cost_per_user": cost, "outcomes": rows}


# Online policy against the holdout (stage 8) ----------------------------------------------------

def _online_lifts(users: pd.DataFrame) -> dict:
    g = users["group"].map({1: 1, -1: 0})          # candidate = 1, holdout = 0 (the helpers' arm codes)
    keep = g.notna()
    u, g = users[keep], g[keep].astype(int)
    out = {}
    for name, _, kind, m in OUTCOMES:
        if kind == "redeem":
            rows = u[g.eq(1) & u["action"].gt(0)]
            out[name] = {"candidate": float(rows[m].mean()) if len(rows) else None, "holdout": None,
                         "users": int(len(rows))}
            continue
        if kind == "mean":
            stat = welch(u.loc[g.eq(1), m], u.loc[g.eq(0), m])
        else:
            num, den = m
            stat = ratio_difference(u[num], u[den], g)
            if stat and kind == "churn":
                stat = {**stat, "candidate": 1 - stat["candidate"], "incumbent": 1 - stat["incumbent"],
                        "effect": -stat["effect"], "lower": -stat["upper"], "upper": -stat["lower"]}
        out[name] = None if not stat else {
            "candidate": stat["candidate"], "holdout": stat["incumbent"],
            "lift": {"effect": stat["effect"], "lower": stat["lower"], "upper": stat["upper"], "se": stat["se"]}}
    return out


def against_online(data: Path, spec: RoundSpec, base: dict) -> dict:
    """Candidate − holdout for each outcome, and the online lift minus the baseline lift (observed and predicted).

    The differences are descriptive: the baseline lift comes from other users months earlier. Their intervals
    combine the two standard errors as independent (different users).
    """
    users = per_user(data, "online", base["end_day"])
    online = _online_lifts(users)
    rows = []
    for row in base["outcomes"]:
        item = {"name": row["name"], "category": row["category"], "online": online[row["name"]]}
        lift_now = (online[row["name"]] or {}).get("lift")
        if lift_now and row["predicted_lift"] is not None and row["predicted_lift_se"] is not None:
            d = lift_now["effect"] - row["predicted_lift"]
            s = float(np.sqrt(lift_now["se"] ** 2 + row["predicted_lift_se"] ** 2))
            item["online_minus_predicted"] = {"effect": d, "lower": d - Z * s, "upper": d + Z * s, "se": s}
        if lift_now and row["observed_lift"] is not None and row.get("observed_lift_se") is not None:
            d = lift_now["effect"] - row["observed_lift"]
            s = float(np.sqrt(lift_now["se"] ** 2 + row["observed_lift_se"] ** 2))
            item["online_minus_observed"] = {"effect": d, "lower": d - Z * s, "upper": d + Z * s, "se": s}
        rows.append(item)
    candidate_cost = float(users.loc[users["group"].eq(1), "cost"].mean())
    primary = next(r for r in base["outcomes"] if r["kind"] == "mean")
    lift_online = (online[primary["name"]] or {}).get("lift")

    def per_extra(cost: float, lift_value: float | None) -> float | None:
        return float(cost / lift_value) if lift_value and lift_value > 0 else None

    return {"candidate_users": int(users["group"].eq(1).sum()), "holdout_users": int(users["group"].eq(-1).sum()),
            "outcomes": rows,
            "cost": {"baseline_per_user": base["cost_per_user"], "candidate_per_user": candidate_cost,
                     "baseline_predicted_per_extra_outcome": per_extra(base["cost_per_user"], primary["predicted_lift"]),
                     "baseline_observed_per_extra_outcome": per_extra(base["cost_per_user"], primary["observed_lift"]),
                     "online_per_extra_outcome": per_extra(candidate_cost, lift_online["effect"] if lift_online else None),
                     "online_lift_includes_zero": bool(lift_online and lift_online["lower"] <= 0 <= lift_online["upper"]),
                     "baseline_observed_lift_includes_zero": bool(
                         primary["observed_lift_ci"] and primary["observed_lift_ci"][0] <= 0 <= primary["observed_lift_ci"][1])}}
