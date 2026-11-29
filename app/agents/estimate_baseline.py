"""Estimate · prediction baseline: train a model of who retains without a coupon, then read its top-20% rule.

Y = 1 when a user's first completed order in the label week [H, H + campaign) is followed by a second completed
order within 30 days of it. H is the latest week start whose reorder window and label lag end by the campaign
start C: H = C − (primary_hours + label_lag_hours). X is the plan's features as of H, built from the order log
before H. The same feature function builds the features as of C, which score every user for the rule.

The strategy ranks all users by score and gives the top `coverage` share a coupon: equal thirds by score get the
5%, 15% and 25% coupon, the highest third the smallest. Its retention rate comes from a retention model g(X, T)
fit on the randomized arms of the first experiment (`strategy`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.agents.contracts import RoundSpec

DAY = pd.Timedelta(days=1)
MODELS = {"logistic_regression": "Logistic regression", "lightgbm": "LightGBM"}
SPLITS = (("train", 0.6), ("validation", 0.2), ("test", 0.2))
TIER_FOLDS, TIER_DRAWS, TIER_THREADS = 5, 200, 8  # cross-fitting folds, bootstrap draws, threads


def label_start(spec: RoundSpec, campaign_start: pd.Timestamp) -> pd.Timestamp:
    """H: the label week ends, its 30-day reorder window closes and the label lag passes by the campaign start."""
    return campaign_start - pd.Timedelta(hours=spec.primary_hours + spec.label_lag_hours)


def features_at(history: dict[str, pd.DataFrame], at: pd.Timestamp) -> pd.DataFrame:
    """The plan's ten features as of `at`, from completed orders before it. One row per user, user_id order.

    `registered` is False for users who signed up after `at`; their features are zero.
    """
    people = history["users"].sort_values("user_id").reset_index(drop=True)
    orders = history["orders"]
    done = orders[orders["order_completed_time"] < at]
    age = (at - done["order_completed_time"]) / DAY
    in90, in28 = age <= 90, age <= 28
    by = done["user_id"]

    def per_user(values: pd.Series, how: str, fill: float = 0.0) -> np.ndarray:
        return values.groupby(by[values.index]).agg(how).reindex(people["user_id"]).fillna(fill).to_numpy()

    registered = people["signup_time"].lt(at).to_numpy()
    recent = per_user(age[in90], "min", np.nan)
    activity = history["activity"]
    active = activity[activity["activity_time"].eq(at)].set_index("user_id")["active_days_7d"]
    if active.empty:
        raise ValueError(f"No app activity recorded at {at.isoformat()}.")
    frame = pd.DataFrame({
        "user_id": people["user_id"].to_numpy(),
        "registered": registered,
        "account_days": np.where(registered, np.floor((at - people["signup_time"]) / DAY), 0).astype(int),
        "lifetime_orders": per_user(age, "count").astype(int),
        "order_recency_days": np.where(np.isnan(recent), 91, np.minimum(np.ceil(np.nan_to_num(recent)), 91)).astype(int),
        "orders_7d": per_user(age[age <= 7], "count").astype(int),
        "orders_28d": per_user(age[in28], "count").astype(int),
        "orders_90d": per_user(age[in90], "count").astype(int),
        "subtotal_median_90d": per_user(done.loc[in90, "order_subtotal_usd"], "median").round(2),
        "threshold_hit_share": per_user(done.loc[in90, "threshold_hit"].astype(float), "mean").round(3),
        "active_days_7d": active.reindex(people["user_id"]).fillna(0).astype(int).to_numpy(),
        "coupon_order_share_28d": per_user(done.loc[in28, "coupon_used"].astype(float), "mean"),
        "member": np.where(registered, people["member"].to_numpy(), 0),
    })
    frame["feature_time"] = at - pd.Timedelta(hours=2)
    return frame


def labels(orders: pd.DataFrame, users: pd.Series, start: pd.Timestamp, window_hours: int,
           reorder_days: int) -> pd.DataFrame:
    """First completed order in [start, start + window) and a second completed order within `reorder_days` of it."""
    done = orders[["user_id", "order_completed_time"]]
    window = done[done["order_completed_time"].ge(start)
                  & done["order_completed_time"].lt(start + pd.Timedelta(hours=window_hours))]
    first = window.groupby("user_id")["order_completed_time"].min().rename("first_order_time")
    later = done.merge(first, left_on="user_id", right_index=True)
    second = later[later["order_completed_time"].gt(later["first_order_time"])
                   & later["order_completed_time"].le(later["first_order_time"] + reorder_days * DAY)]
    out = pd.DataFrame({"user_id": users.to_numpy()})
    out["first_order_time"] = out["user_id"].map(first)
    out["y"] = out["user_id"].isin(second["user_id"]).astype(int)
    return out


def _models(seed: int) -> dict:
    # Fixed settings, no early stopping: the validation split picks the model, so it must not also tune it.
    return {"logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "lightgbm": LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                                       random_state=seed, n_jobs=2, verbose=-1)}


def split_users(frame: pd.DataFrame, seed: int) -> pd.Series:
    """Random 60/20/20 split of the users, by a fixed seed."""
    order = np.random.default_rng(seed).permutation(len(frame))
    cut = np.cumsum([round(share * len(frame)) for _, share in SPLITS])[:-1]
    names = np.empty(len(frame), dtype=object)
    for (name, _), part in zip(SPLITS, np.split(order, cut), strict=True):
        names[part] = name
    return pd.Series(names, index=frame.index)


def top_share(score: np.ndarray, user_id: np.ndarray, share: float) -> tuple[np.ndarray, int]:
    """The top `share` of users by score; ties at the cut go to the lower user_id. Also returns how many users
    share the cut score, so the report can say how much the tie rule decided."""
    k = int(round(share * len(score)))
    order = np.lexsort((user_id, -score))
    chosen = np.zeros(len(score), dtype=bool)
    chosen[order[:k]] = True
    cut = score[order[k - 1]] if k else np.inf
    return chosen, int(np.isclose(score, cut, rtol=0, atol=1e-12).sum())


def _metrics(y: np.ndarray, p: np.ndarray, constant: float) -> dict:
    return {"users": len(y), "auc": float(roc_auc_score(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "mse": float(np.mean((p - y) ** 2)), "mse_constant": float(np.mean((constant - y) ** 2)),
            "mean_predicted": float(p.mean()), "observed": float(y.mean())}


def fit(table: pd.DataFrame, features: list[str], spec: RoundSpec, seed: int) -> tuple[dict, object]:
    """Fit both models on train, pick the lower validation LogLoss, report every split once."""
    fitted, rows = {}, []
    parts = {name: table[table["split"].eq(name)] for name, _ in SPLITS}
    train = parts["train"]
    constant = float(train["y"].mean())
    for key, model in _models(seed).items():
        model.fit(train[features], train["y"])
        fitted[key] = model
        for name, part in parts.items():
            rows.append({"model": key, "split": name,
                         **_metrics(part["y"].to_numpy(), model.predict_proba(part[features])[:, 1], constant)})
    validation = {r["model"]: r["log_loss"] for r in rows if r["split"] == "validation"}
    selected = min(validation, key=validation.get)
    test = parts["test"]
    score = fitted[selected].predict_proba(test[features])[:, 1]
    y = test["y"].to_numpy()
    fpr, tpr, _ = roc_curve(y, score)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))
    decile = pd.qcut(pd.Series(score).rank(method="first"), 10, labels=False).to_numpy()
    top, ties = top_share(score, test["user_id"].to_numpy(), spec.coverage)
    return {"selected": selected, "train_rate": constant, "metrics": rows,
            "roc": {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist()},
            "deciles": [{"decile": d + 1, "users": int((decile == d).sum()), "predicted": float(score[decile == d].mean()),
                         "observed": float(y[decile == d].mean())} for d in range(10)],
            "top": {"share": spec.coverage, "users": int(top.sum()), "observed": float(y[top].mean()),
                    "rest_observed": float(y[~top].mean()), "positives_captured": float(y[top].sum() / max(y.sum(), 1)),
                    "tied_at_cut": ties}}, fitted[selected]


def _cell(frame: pd.DataFrame) -> dict:
    y = frame["outcome"].to_numpy(dtype=float)
    return {"users": len(y), "positives": int(y.sum()), "rate": float(y.mean()) if len(y) else float("nan"),
            "cost_per_user": float(frame["cost"].mean()) if len(y) else float("nan")}


def tiers(users: int, arms: int) -> np.ndarray:
    """Coupon arm of each chosen user, in score order (high to low): equal thirds, highest third arm 1."""
    return np.concatenate([np.full(len(part), arm) for arm, part in
                           enumerate(np.array_split(np.arange(users), arms), start=1)])


class _Retention:
    """g(X, T): one LightGBM with the coupon arm as an input (the S-Learner settings), cross-fitted.

    Every user has a fold. Fold model k is fit on the randomized users outside fold k and scores the chosen users
    in fold k, so no user is scored by a model that saw their own outcome. Holdout users were never in training
    and are scored the same way.
    """

    def __init__(self, features: list[str], fold_of: pd.Series, seed: int):
        self.features, self.fold_of, self.seed = features, fold_of, seed

    def predict(self, randomized: pd.DataFrame, chosen: pd.DataFrame, arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predicted retention of every chosen user with their coupon and with no coupon."""
        from app.agents.estimate_models import TREE
        from app.causal.learners import _clf

        train_fold = self.fold_of.loc[randomized["user_id"]].to_numpy()
        score_fold = self.fold_of.loc[chosen["user_id"]].to_numpy()
        own, none = np.zeros(len(chosen)), np.zeros(len(chosen))
        for k in range(TIER_FOLDS):
            fit = randomized[train_fold != k]
            model = _clf(self.seed + k, {**TREE, "n_jobs": 1}).fit(
                fit[self.features].assign(action=fit["group"].to_numpy()), fit["outcome"].to_numpy())
            rows = score_fold == k
            x = chosen.loc[rows, self.features]
            own[rows] = model.predict_proba(x.assign(action=arm[rows]))[:, 1]
            none[rows] = model.predict_proba(x.assign(action=0))[:, 1]
        return own, none


def strategy(joined: pd.DataFrame, scores: pd.DataFrame, features: list[str], seed: int, actions: list[str]) -> dict:
    """Estimated retention of the baseline strategy: the top share by score get a coupon, in thirds by score.

    1. g(X, T) is fit on the randomized arms of the first experiment, cross-fitted (_Retention).
    2. Each chosen user is predicted with the coupon the strategy gives them, and with no coupon.
    3. Strategy rate = share x (chosen, predicted with their coupon) + (1 - share) x (not chosen, observed rate in
       the no-coupon arm). The no-coupon reference uses the chosen users predicted with no coupon, so the
       difference is share x (chosen: predicted with their coupon - predicted with no coupon).
    The CI is a bootstrap: resample the randomized users within each arm, refit the cross-fitted model and redo
    2-3, so each draw repeats the point estimator. As a model-free check, the same difference is read from the
    users who were randomly given the strategy's coupon and the no-coupon users of each third (bootstrapped in
    the same draws). A draw whose model never splits on the coupon gives a difference of exactly 0; their count
    is recorded, because such draws pile up at 0 and make the model CI too narrow.
    """
    order = scores[scores["baseline_chosen"]].sort_values(["score", "user_id"], ascending=[False, True])
    chosen = order[["user_id"]].merge(joined[["user_id", *features]], on="user_id", how="left")
    if chosen[features].isna().any().any():
        raise ValueError("A chosen user has no features at the campaign start.")
    arms = len(actions) - 1
    arm_ids = tiers(len(chosen), arms)
    share = len(chosen) / len(scores)
    randomized = joined[joined["group"].ge(0)].reset_index(drop=True)
    users = np.sort(joined["user_id"].to_numpy())
    fold_of = pd.Series(np.random.default_rng(seed).permutation(len(users)) % TIER_FOLDS, index=users)
    retention = _Retention(features, fold_of, seed)
    tier_of = pd.Series(arm_ids, index=chosen["user_id"].to_numpy())

    def estimate(sample: pd.DataFrame) -> tuple[float, float, float, np.ndarray, np.ndarray]:
        own, none = retention.predict(sample, chosen, arm_ids)
        tier = sample["user_id"].map(tier_of)
        rest = sample.loc[tier.isna() & sample["group"].eq(0), "outcome"].mean()
        rule = share * own.mean() + (1 - share) * rest
        reference = share * none.mean() + (1 - share) * rest
        observed = share * sum((arm_ids == arm).mean()
                               * (sample.loc[tier.eq(arm) & sample["group"].eq(arm), "outcome"].mean()
                                  - sample.loc[tier.eq(arm) & sample["group"].eq(0), "outcome"].mean())
                               for arm in range(1, arms + 1))
        return rule, reference, observed, own, none

    from joblib import Parallel, delayed

    rule, reference, observed, own, none = estimate(randomized)
    rng = np.random.default_rng(seed + 1)
    by_arm = [randomized.index[randomized["group"].eq(a)].to_numpy() for a in range(len(actions))]
    samples = [np.concatenate([rng.choice(ix, len(ix)) for ix in by_arm]) for _ in range(TIER_DRAWS)]
    results = Parallel(n_jobs=TIER_THREADS, prefer="threads")(
        delayed(estimate)(randomized.loc[rows].reset_index(drop=True)) for rows in samples)
    draws = np.array([result[:3] for result in results])
    quantiles = lambda values: [float(v) for v in np.quantile(values, [0.025, 0.975])]  # noqa: E731
    tier = randomized["user_id"].map(tier_of)
    rows = []
    for arm in range(1, arms + 1):
        mask = arm_ids == arm
        rows.append({"arm": arm, "users": int(mask.sum()), "predicted": float(own[mask].mean()),
                     "predicted_no_coupon": float(none[mask].mean()),
                     "observed_same_coupon": _cell(randomized[tier.eq(arm) & randomized["group"].eq(arm)]),
                     "observed_no_coupon": _cell(randomized[tier.eq(arm) & randomized["group"].eq(0)])})
    rest = _cell(randomized[tier.isna() & randomized["group"].eq(0)])
    in_experiment = int(chosen["user_id"].isin(randomized["user_id"]).sum())
    return {"share": share, "total_users": len(scores), "chosen_users": len(chosen),
            "chosen_in_experiment": in_experiment, "holdout_chosen": len(chosen) - in_experiment,
            "tiers": rows, "not_chosen": {"users": len(scores) - len(chosen), "observed_no_coupon": rest},
            "strategy_rate": float(rule), "no_coupon_rate": float(reference), "difference": float(rule - reference),
            "strategy_ci": quantiles(draws[:, 0]), "no_coupon_ci": quantiles(draws[:, 1]),
            "difference_ci": quantiles(draws[:, 0] - draws[:, 1]),
            "observed_difference": float(observed), "observed_difference_ci": quantiles(draws[:, 2]),
            "zero_draws": int(np.isclose(draws[:, 0], draws[:, 1], rtol=0, atol=1e-15).sum()),
            "cost_per_user": float(sum(r["users"] * r["observed_same_coupon"]["cost_per_user"] for r in rows)
                                   / len(scores)),
            "bootstrap_draws": TIER_DRAWS, "folds": TIER_FOLDS}


def run(history: dict[str, pd.DataFrame], snapshot: pd.DataFrame, joined: pd.DataFrame,
        spec: RoundSpec, campaign_start: pd.Timestamp) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    """Train on the label week before the campaign, score every user at the campaign start, read the rule.

    Returns the model record, the rule record, the training table and the per-user scores.
    """
    features = list(spec.features)
    start = label_start(spec, campaign_start)
    window = spec.treatment_hours
    reorder_days = (spec.primary_hours - spec.treatment_hours) // 24
    at_h = features_at(history, start)
    table = at_h.merge(labels(history["orders"], at_h["user_id"], start, window, reorder_days), on="user_id")
    table["split"] = None
    registered = table["registered"].to_numpy()
    table.loc[registered, "split"] = split_users(table[registered], spec.seed + 8)
    model_record, model = fit(table[registered], features, spec, spec.seed + 8)
    at_c = features_at(history, campaign_start)
    score = model.predict_proba(at_c[features])[:, 1]
    chosen, ties = top_share(score, at_c["user_id"].to_numpy(), spec.coverage)
    scores = pd.DataFrame({"user_id": at_c["user_id"], "score": score, "baseline_chosen": chosen})
    # Users whose log needed an earlier signup than the snapshot's account_days (orders before signup otherwise).
    snapshot_days = snapshot.set_index("user_id").reindex(at_c["user_id"])["account_days"].to_numpy()
    signup_moved = int((at_c["account_days"].to_numpy() > snapshot_days).sum())
    model_record.update({
        "label_start": start.isoformat(), "label_end": (start + pd.Timedelta(hours=window)).isoformat(),
        "reorder_days": reorder_days, "feature_time": start.isoformat(), "scored_at": campaign_start.isoformat(),
        "users": len(table), "registered": int(registered.sum()), "not_registered": int((~registered).sum()),
        "label_positives": int(table.loc[registered, "y"].sum()),
        "label_rate": float(table.loc[registered, "y"].mean()),
        "splits": {name: int(table["split"].eq(name).sum()) for name, _ in SPLITS},
        "orders_before_campaign": len(history["orders"]), "signup_moved": signup_moved,
        # Users who signed up after H are scored at C but were never in training (outside its population).
        "scored_users": len(scores), "scored_not_in_training": int((~registered & at_c["registered"].to_numpy()).sum()),
        "chosen_not_in_training": int((~registered & chosen).sum()),
        "chosen_tied_at_cut": ties, "features": features,
    })
    policy = strategy(joined, scores, features, spec.seed + 9, [a.name for a in spec.actions])
    return model_record, policy, table, scores
