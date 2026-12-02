"""Online test · outcomes over time, cannibalization and interference of the policy test (stage 8).

Every value compares the candidate arm (group 1) with the incumbent arm (group 0), per assigned user, as a
plain difference in means with a Welch 95% interval, unless stated. The primary decision is not made here:
it stays with online_test.read_policy (triggered users, CUPED). This module describes how the effect moves
over time and where it may be overstated, and raises flags for a reviewer.

- Outcomes at maturity: each outcome of plan online.outcomes once, in its own window.
- Weekly guardrails: each 7-day week from treatment start to the end of the test. Order-based rates are ratios
  of sums per arm, with the standard error linearized by user (z_i = (num_i - R den_i) / mean(den)), so users
  with several orders are handled correctly.
- Flags: an outcome whose 95% interval lies wholly on its harmful side. Weekly values use a Bonferroni-adjusted
  interval across the weeks, because many weekly looks at 95% would flag something by chance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student_t

from app.agents.contracts import OnlineOutcome, RoundSpec

Z = 1.959963984540054
WEEK_HOURS = 168
# Windows of the cannibalization check, in days after treatment start: the policy test period, then the
# primary outcome's reorder window, then the two post-period windows.
WINDOWS = ((0, 7), (7, 37), (37, 67), (67, 97))


def _interval(effect: float, se: float, z: float = Z) -> dict:
    return {"effect": float(effect), "se": float(se), "lower": float(effect - z * se), "upper": float(effect + z * se)}


def welch(a: pd.Series, b: pd.Series) -> dict | None:
    """Mean of a minus mean of b, with the Welch standard error and a 95% normal interval."""
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    if len(a) < 2 or len(b) < 2:
        return None
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {"candidate": float(a.mean()), "incumbent": float(b.mean()), **_interval(a.mean() - b.mean(), se),
            "n": int(len(a) + len(b))}


def ratio_difference(num: pd.DataFrame, den: pd.DataFrame, group: pd.Series) -> dict | None:
    """Ratio of sums per arm (Σnum / Σden over every assigned user of the arm), candidate minus incumbent.

    `num` and `den` are per-user sums (zeros kept). The variance of each ratio is the variance of the user-level
    linearization z_i = (num_i − R·den_i) / mean(den), divided by the number of users.
    """
    parts = {}
    for arm in (1, 0):
        mask = group.eq(arm)
        n, d = num[mask].astype(float), den[mask].astype(float)
        if len(n) < 2 or d.sum() <= 0:
            return None
        r = n.sum() / d.sum()
        z = (n - r * d) / d.mean()
        parts[arm] = (r, z.var(ddof=1) / len(z))
    (r1, v1), (r0, v0) = parts[1], parts[0]
    return {"candidate": float(r1), "incumbent": float(r0), **_interval(r1 - r0, np.sqrt(v1 + v0)),
            "n": int(group.isin([0, 1]).sum())}


# Per-user table ---------------------------------------------------------------------------------

def _orders(trial, assignments: pd.DataFrame) -> pd.DataFrame:
    orders = trial.tables.get("orders")
    if orders is None or orders.empty:
        return pd.DataFrame()
    o = orders.merge(assignments[["user_id", "group", "assigned_time", "action"]], on="user_id")
    o["day"] = (o["order_placed_time"] - o["assigned_time"]).dt.total_seconds() / 86400
    o["done"] = o["order_status"].eq("completed").astype(int)
    o["canceled"] = o["is_canceled"].astype(int)
    o["refunded"] = (o["refund_status"].isin(["partial", "full"]) & o["done"].eq(1)).astype(int)
    o["contribution"] = (o["platform_revenue_before_discounts"] - o["variable_order_cost"]
                         - o["platform_funded_coupon_cost"])
    o["gmv"] = o["order_subtotal_usd"] * o["done"]
    o["coupon_order"] = (o["coupon_id"].notna() & o["done"].eq(1)).astype(int)
    o["one"] = 1
    return o


def _per_user(o: pd.DataFrame, users: pd.Index, mask: pd.Series, columns: list[str]) -> pd.DataFrame:
    if o.empty:
        return pd.DataFrame(0.0, index=users, columns=columns)
    return o[mask].groupby("user_id")[columns].sum().reindex(users).fillna(0.0)


# Outcomes at maturity ---------------------------------------------------------------------------

def _rate(users: pd.DataFrame, column: str, mask: pd.Series | None = None) -> dict | None:
    rows = users if mask is None else users[mask]
    return welch(rows.loc[rows["group"].eq(1), column], rows.loc[rows["group"].eq(0), column])


def at_maturity(spec: RoundSpec, users: pd.DataFrame, assigned: pd.Timestamp, read_at: pd.Timestamp,
                report: dict) -> list[dict]:
    """One row per outcome of the plan that is read once (not weekly), in the plan's order."""
    computed = {
        "order_rate_24h": lambda: _rate(users, "order_24h"),
        "order_rate_7d": lambda: _rate(users, "ordered"),
        "coupon_redemption_rate_7d": lambda: _rate(users, "redeemed", users["action"].gt(0)),
        "order_and_reorder_rate_30d": lambda: _rate(users, "order_and_reorder_30d"),
        "30_day_reorder_rate": lambda: _rate(users, "reorder_30d", users["ordered"].eq(1)),
        "post_campaign_order_rate_31_60d": lambda: _rate(users, "ordered_31_60d"),
        "post_campaign_order_rate_31_90d": lambda: _rate(users, "ordered_31_90d"),
    }
    rows = []
    for outcome in spec.online.outcomes:
        if outcome.weekly:
            continue
        mature = assigned + pd.Timedelta(hours=outcome.end_hours + spec.label_lag_hours)
        row = {"name": outcome.name, "category": outcome.category, "label": outcome.label,
               "end_hours": outcome.end_hours, "mature_at": mature.isoformat(), "after_final_read": bool(mature > read_at),
               "better": outcome.better, "descriptive": outcome.descriptive, "table_only": outcome.table_only}
        if outcome.name == "30_day_churn_rate":
            reorder = computed["30_day_reorder_rate"]()
            stat = reorder and {**reorder, "candidate": 1 - reorder["candidate"], "incumbent": 1 - reorder["incumbent"],
                                "effect": -reorder["effect"], "lower": -reorder["upper"], "upper": -reorder["lower"]}
        elif outcome.name == "cost_per_incremental_outcome":
            ratio = report.get("cost_per_incremental_outcome")
            stat = ({"effect": ratio["estimate"], "lower": ratio.get("lower"), "upper": ratio.get("upper"),
                     "method": ratio.get("method")} if isinstance(ratio, dict) else None)
            row["note"] = None if stat else "primary interval includes zero"
        else:
            stat = computed[outcome.name]() if outcome.name in computed else None
        rows.append({**row, **(stat or {}), "available": stat is not None})
    return rows


# Weekly guardrails ------------------------------------------------------------------------------

def weekly_guardrails(spec: RoundSpec, o: pd.DataFrame, users: pd.DataFrame, tickets: pd.DataFrame,
                      assigned: pd.Timestamp, read_at: pd.Timestamp) -> tuple[list[dict], dict]:
    """Every weekly guardrail in each 7-day week, and over the whole test (days 0 to the end)."""
    weekly = [o_ for o_ in spec.online.outcomes if o_.weekly]
    if not weekly:
        return [], {}
    end_hours = max(o_.end_hours for o_ in weekly)
    weeks = int(np.ceil(end_hours / WEEK_HOURS))
    index, group = users.index, users["group"]

    def stats(lo_hours: float, hi_hours: float) -> dict:
        lo, hi = lo_hours / 24, hi_hours / 24
        in_window = (o["day"] >= lo) & (o["day"] < hi) if not o.empty else None
        per = _per_user(o, index, in_window, ["canceled", "one", "refunded", "done", "contribution"])
        out = {}
        for outcome in weekly:
            name = outcome.name
            if name == "cancellation_rate_7d":
                out[name] = ratio_difference(per["canceled"], per["one"], group)
            elif name == "refund_rate_7d":
                out[name] = ratio_difference(per["refunded"], per["done"], group)
            elif name == "average_profit_per_user":
                out[name] = welch(per.loc[group.eq(1), "contribution"], per.loc[group.eq(0), "contribution"])
            elif name == "manual_support_ticket_volume":
                if tickets.empty:
                    out[name] = None
                    continue
                hours = (tickets["ticket_opened_time"] - tickets["assigned_time"]).dt.total_seconds() / 3600
                rows = tickets[(hours >= lo_hours) & (hours < hi_hours)]
                count = rows.groupby("user_id").size().reindex(index).fillna(0) * 1000
                # The data records no ticket at all in this window: no value, not a zero.
                out[name] = None if rows.empty else welch(count[group.eq(1)], count[group.eq(0)])
            else:
                out[name] = None
        return out

    rows = []
    for week in range(1, weeks + 1):
        lo, hi = (week - 1) * WEEK_HOURS, min(week * WEEK_HOURS, end_hours)
        mature = assigned + pd.Timedelta(hours=hi + spec.label_lag_hours)
        rows.append({"week": week, "start_day": lo / 24, "end_day": hi / 24, "days": (hi - lo) / 24,
                     "mature_at": mature.isoformat(), "after_final_read": bool(mature > read_at),
                     "metrics": stats(lo, hi)})
    total_mature = assigned + pd.Timedelta(hours=end_hours + spec.label_lag_hours)
    total = {"start_day": 0, "end_day": end_hours / 24, "mature_at": total_mature.isoformat(),
             "after_final_read": bool(total_mature > read_at), "metrics": stats(0, end_hours)}
    return rows, total


# Flags ------------------------------------------------------------------------------------------

def harmful(stat: dict | None, better: str, z_scale: float = 1.0) -> bool:
    """True when the interval (widened by z_scale) lies wholly on the harmful side of zero."""
    if not stat or stat.get("lower") is None or stat.get("upper") is None:
        return False
    if z_scale != 1.0:
        half = (stat["upper"] - stat["lower"]) / 2 * z_scale
        lower, upper = stat["effect"] - half, stat["effect"] + half
    else:
        lower, upper = stat["lower"], stat["upper"]
    return upper < 0 if better == "higher" else lower > 0


def flags(spec: RoundSpec, maturity: list[dict], weekly: list[dict], total: dict) -> tuple[list[dict], float]:
    """Outcomes whose interval lies wholly on the harmful side. Returns the flags and the weekly z."""
    outcomes = {o.name: o for o in spec.online.outcomes}
    out = []
    for row in maturity:
        if not row["descriptive"] and not row["table_only"] and row.get("available") and harmful(row, row["better"]):
            out.append({"name": row["name"], "where": "at maturity", "effect": row["effect"], "lower": row["lower"],
                        "upper": row["upper"], "after_final_read": row["after_final_read"]})
    for name, stat in (total.get("metrics") or {}).items():
        if harmful(stat, outcomes[name].better):
            out.append({"name": name, "where": f"days 0–{total['end_day']:g}", **{k: stat[k] for k in ("effect", "lower", "upper")},
                        "after_final_read": total["after_final_read"]})
    looks = max(len(weekly), 1)
    z_week = float(norm.ppf(1 - 0.025 / looks))
    for row in weekly:
        for name, stat in row["metrics"].items():
            if harmful(stat, outcomes[name].better, z_week / Z):
                out.append({"name": name, "where": f"week {row['week']}", **{k: stat[k] for k in ("effect", "lower", "upper")},
                            "after_final_read": row["after_final_read"]})
    return out, z_week


# Cannibalization --------------------------------------------------------------------------------

def _diff(per: pd.DataFrame, column: str, a: int, b: int) -> dict | None:
    stat = welch(per.loc[per["group"].eq(a), column], per.loc[per["group"].eq(b), column])
    return stat and {**stat, "mean_a": stat.pop("candidate"), "mean_b": stat.pop("incumbent")}


def _hajek(y: pd.Series, w: pd.Series) -> tuple[float, float]:
    """Weighted mean with weights 1/p and its linearized variance."""
    mean = float((w * y).sum() / w.sum())
    return mean, float(((w * (y - mean)) ** 2).sum() / w.sum() ** 2)


def cannibalization(o: pd.DataFrame, items: pd.DataFrame, users: pd.DataFrame, snapshot: pd.DataFrame,
                    assigned: pd.Timestamp, read_at: pd.Timestamp, spec: RoundSpec) -> dict:
    measures = ["done", "gmv", "coupon_order", "platform_funded_coupon_cost", "contribution"]
    per = users[["group", "action", "exploration_action_probability"]].copy()
    windows = []
    for lo, hi in WINDOWS:
        mask = (o["day"] >= lo) & (o["day"] < hi) if not o.empty else None
        part = _per_user(o, users.index, mask, measures)
        for m in measures:
            per[f"{m}_{lo}_{hi}"] = part[m]
        mature = assigned + pd.Timedelta(hours=hi * 24 + spec.label_lag_hours)
        windows.append({"start_day": lo, "end_day": hi, "mature_at": mature.isoformat(),
                        "after_final_read": bool(mature > read_at),
                        **{m: _diff(per, f"{m}_{lo}_{hi}", 1, 0) for m in ("done", "gmv", "contribution")}})
    for m in measures:
        per[f"{m}_all"] = per[[f"{m}_{lo}_{hi}" for lo, hi in WINDOWS]].sum(axis=1)
    total = {"start_day": WINDOWS[0][0], "end_day": WINDOWS[-1][1],
             **{m: _diff(per, f"{m}_all", 1, 0) for m in ("done", "gmv", "contribution")}}

    # Orders that would happen anyway: coupon orders against extra orders over the no-coupon holdout, days 0-7.
    first = f"{WINDOWS[0][0]}_{WINDOWS[0][1]}"
    deadweight = {}
    for arm, name in ((1, "Candidate"), (0, "Incumbent")):
        extra = _diff(per, f"done_{first}", arm, -1)
        rows = per[per["group"].eq(arm)]
        coupon_orders, coupon_cost = float(rows[f"coupon_order_{first}"].mean()), float(rows[f"platform_funded_coupon_cost_{first}"].mean())
        done = float(rows[f"done_{first}"].sum())
        entry = {"coupon_orders": coupon_orders, "coupon_cost": coupon_cost, "extra_orders": extra,
                 "contribution_per_order": float(rows[f"contribution_{first}"].sum() / done) if done else None}
        if extra and coupon_orders > 0:
            entry["anyway_share"] = {"effect": 1 - extra["effect"] / coupon_orders,
                                     "lower": 1 - extra["upper"] / coupon_orders, "upper": 1 - extra["lower"] / coupon_orders}
            entry["cost_per_extra_order"] = coupon_cost / extra["effect"] if extra["effect"] > 0 else None
        deadweight[name] = entry

    # Pull-forward by user type, from the exploration arm: coupons drawn at random with known probabilities,
    # so coupon against no coupon is randomized inside each lifecycle group (Hajek weights 1/p).
    pull = {}
    explore = per[per["group"].eq(-2)].join(snapshot.set_index("user_id")[["lifecycle"]])
    if not explore.empty and "lifecycle" in explore:
        explore["type"] = np.where(explore["lifecycle"].eq("active"), "active", "new or dormant")
        explore["weight"] = 1 / explore["exploration_action_probability"].astype(float)
        for kind, rows in explore.groupby("type"):
            coupon, none, weight = rows["action"].gt(0), rows["action"].eq(0), rows["weight"]
            entry = {"coupon_users": int(coupon.sum()), "no_coupon_users": int(none.sum())}
            for lo, hi in WINDOWS[:2]:
                column = f"done_{lo}_{hi}"
                if coupon.sum() < 2 or none.sum() < 2:
                    entry[f"{lo}_{hi}"] = None
                    continue
                m1, v1 = _hajek(rows.loc[coupon, column], weight[coupon])
                m0, v0 = _hajek(rows.loc[none, column], weight[none])
                entry[f"{lo}_{hi}"] = {"coupon": m1, "no_coupon": m0, **_interval(m1 - m0, np.sqrt(v1 + v0))}
            pull[kind] = entry

    # Basket: subtotal per completed order and price per item, days 0-7, ratio of sums linearized by user.
    basket = {}
    if not o.empty:
        done = o[(o["day"] >= WINDOWS[0][0]) & (o["day"] < WINDOWS[0][1]) & o["done"].eq(1)]
        index, group = users.index, users["group"]
        sums = done.groupby("user_id")[["order_subtotal_usd", "one"]].sum().reindex(index).fillna(0)
        basket["subtotal_per_order"] = ratio_difference(sums["order_subtotal_usd"], sums["one"], group)
        if items is not None and not items.empty:
            lines = items.merge(done[["order_id", "user_id"]], on="order_id")
            prices = lines.groupby("user_id")["item_price_usd"].agg(["sum", "count"]).reindex(index).fillna(0)
            basket["price_per_item"] = ratio_difference(prices["sum"], prices["count"], group)
    return {"windows": windows, "total": total, "deadweight": deadweight, "pull_forward_by_lifecycle": pull,
            "basket": basket, "waiting_for_coupons": "not checked"}


# Interference -----------------------------------------------------------------------------------

def _hc3_slope(y: np.ndarray, x: np.ndarray, controls: np.ndarray) -> dict | None:
    """OLS slope of y on x with controls, HC3 standard error, t interval at the residual degrees of freedom."""
    design = np.column_stack([x, controls])
    n, k = design.shape
    rank = np.linalg.matrix_rank(design)
    if n - rank < 5:
        return None
    inverse = np.linalg.pinv(design.T @ design)
    beta = inverse @ design.T @ y
    resid = y - design @ beta
    leverage = np.einsum("ij,jk,ik->i", design, inverse, design)
    meat = design.T @ (design * (resid / np.clip(1 - leverage, 1e-8, None))[:, None] ** 2)
    se = float(np.sqrt((inverse @ meat @ inverse)[0, 0]))
    dof = n - rank
    q = float(student_t.ppf(0.975, dof))
    return {"slope": float(beta[0]), "se": se, "lower": float(beta[0] - q * se), "upper": float(beta[0] + q * se),
            "dof": int(dof), "cells": int(n)}


def interference(o: pd.DataFrame, users: pd.DataFrame, allocations: dict, costs: pd.Series) -> dict:
    """The checks the data allow: the two-sided market (zone-day) and the separate coupon budgets."""
    budget = {}
    for arm, name in ((1, "Candidate"), (0, "Incumbent")):
        cap = allocations.get(name, {})
        spent = float(costs[users["group"].eq(arm)].sum())
        budget[name] = {"budget": cap.get("budget"), "reserved_cost": cap.get("reserved_cost"),
                        "reserved_share": cap["reserved_cost"] / cap["budget"] if cap.get("budget") else None,
                        "actual_cost": spent, "within_budget": bool(cap.get("budget")) and spent <= cap["budget"] + 1e-8}
    market = {}
    if not o.empty and {"delivery_zone", "local_date", "prep_started_time", "food_ready_time",
                        "courier_pickup_time", "delivery_capacity"} <= set(o.columns):
        period = o[(o["day"] >= WINDOWS[0][0]) & (o["day"] < WINDOWS[0][1])].copy()
        # No-coupon users: the holdout and policy-arm users whose action is no coupon; their orders carry no coupon.
        period["no_coupon_user"] = (period["group"].eq(-1) | (period["group"].isin([0, 1]) & period["action"].eq(0)))
        period["prep_minutes"] = (period["food_ready_time"] - period["prep_started_time"]).dt.total_seconds() / 60
        period["wait_minutes"] = (period["courier_pickup_time"] - period["food_ready_time"]).dt.total_seconds() / 60
        keys = ["delivery_zone", "local_date"]
        cells = period.groupby(keys).agg(coupon_orders=("coupon_order", "sum"), orders=("one", "sum"),
                                         capacity=("delivery_capacity", "mean"))
        base = period[period["no_coupon_user"]]
        cells = cells.join(base.groupby(keys).agg(prep=("prep_minutes", "mean"), wait=("wait_minutes", "mean"),
                                                  canceled=("canceled", "mean"))).dropna().reset_index()
        if len(cells) >= 10:
            zone = pd.get_dummies(cells["delivery_zone"], drop_first=True, dtype=float).to_numpy()
            day = pd.get_dummies(cells["local_date"], drop_first=True, dtype=float).to_numpy()
            controls = np.column_stack([np.ones(len(cells)), cells["capacity"], np.log(cells["orders"]), zone, day])
            x = cells["coupon_orders"].to_numpy(float) / 100   # per 100 coupon orders in the zone-day
            for name, column in (("prep_minutes", "prep"), ("courier_wait_minutes", "wait"), ("cancellation_rate", "canceled")):
                market[name] = _hc3_slope(cells[column].to_numpy(float), x, controls)
    return {"budget": budget, "two_sided_market": market, "ranking_spillover": "no ranking log",
            "ad_auction": "no ad data", "stock_out": "no stock-out log"}


# Entry point ------------------------------------------------------------------------------------

def analyze(snapshot: pd.DataFrame, trial, allocations: dict, spec: RoundSpec, assigned: pd.Timestamp,
            read_at: pd.Timestamp, report: dict) -> dict:
    """over_time, cannibalization, interference and flags for record["online"]."""
    a = trial.assignments.copy()
    if "exploration_action_probability" not in a:
        a["exploration_action_probability"] = np.nan
    o = _orders(trial, a)
    users = a.set_index("user_id")[["group", "action", "exploration_action_probability"]]
    outcomes = trial.outcomes.set_index("user_id")
    users = users.join(outcomes[[c for c in ("ordered", "order_and_reorder_30d", "reorder_30d", "ordered_31_60d",
                                             "ordered_31_90d") if c in outcomes]])
    deliveries = trial.deliveries.set_index("user_id")
    users["redeemed"] = deliveries["redeemed"].reindex(users.index).astype(float) if "redeemed" in deliveries else np.nan
    first_day = o[(o["day"] >= 0) & (o["day"] < 1) & o["done"].eq(1)] if not o.empty else o
    users["order_24h"] = users.index.isin(first_day["user_id"] if len(first_day) else []).astype(float)
    tickets = trial.tables.get("support_tickets", pd.DataFrame())
    if not tickets.empty:
        tickets = tickets[tickets["handled_by_human"]].merge(a[["user_id", "assigned_time"]], on="user_id")
    maturity = at_maturity(spec, users, assigned, read_at, report)
    weekly, total = weekly_guardrails(spec, o, users, tickets, assigned, read_at)
    flagged, z_week = flags(spec, maturity, weekly, total)
    costs = deliveries["cost"].reindex(users.index).fillna(0.0) if "cost" in deliveries else pd.Series(0.0, index=users.index)
    return {"over_time": {"at_maturity": maturity, "weekly": weekly, "weekly_total": total, "weekly_z": z_week,
                          "users": {str(g): int(n) for g, n in users["group"].value_counts().items()}},
            "cannibalization": cannibalization(o, trial.tables.get("order_items"), users, snapshot, assigned, read_at, spec),
            "interference": interference(o, users, allocations, costs),
            "flags": flagged}


__all__ = ["OnlineOutcome", "analyze", "flags", "harmful", "ratio_difference", "welch"]
