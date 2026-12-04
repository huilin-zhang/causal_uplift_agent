"""Stage 8, Tab 3 (Context and treatment history): the facts of this round that the tab's text needs.

Context: the context columns of the policy test's orders during its 7-day policy test period (holidays, promotion
days, zone events, severe weather, delivery capacity, restaurant availability). They are logged per order, so they
show only the zones and days where users ordered.

Treatment history: whether any user takes part in more than one round (first experiment, policy test, monitoring
weeks), and whether the refreshed snapshot carries history fields beyond the model features.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HISTORY_FIELDS = ("coupons_received_90d", "days_since_last_coupon", "last_coupon_action", "last_coupon_redeemed",
                  "discount_received_90d", "prior_round_arm")


def _days(frame: pd.DataFrame, flag: str) -> list[str]:
    return sorted(str(d) for d in frame.loc[frame[flag], "local_date"].unique())


def context(data: Path, assigned: pd.Timestamp, hours: int) -> dict:
    orders = pd.read_parquet(data / "online_orders.parquet")
    end = assigned + pd.Timedelta(hours=hours)
    week = orders[(orders["order_placed_time"] >= assigned) & (orders["order_placed_time"] < end)].copy()
    week["local_date"] = week["local_date"].astype(str)
    events = week[week["major_local_event"]]
    zones = week.groupby("delivery_zone")["delivery_capacity"].mean()
    return {"start": str(week["local_date"].min()), "end": str(week["local_date"].max()), "orders": int(len(week)),
            "days": int(week["local_date"].nunique()),
            "holiday_days": _days(week, "is_holiday"), "promotion_days": _days(week, "concurrent_promotion"),
            "severe_weather_days": _days(week, "severe_weather"),
            "event_zones": sorted(str(z) for z in events["delivery_zone"].unique()),
            "event_days": sorted(str(d) for d in events["local_date"].unique()),
            "event_zone_days": int(events[["delivery_zone", "local_date"]].drop_duplicates().shape[0]),
            "capacity": [float(week["delivery_capacity"].min()), float(week["delivery_capacity"].max())],
            "capacity_zone_means": [float(zones.min()), float(zones.max())] if len(zones) else None,
            "availability": [float(week["restaurant_availability"].min()),
                             float(week["restaurant_availability"].max())]}


def history(data: Path, refreshed: pd.DataFrame, online: pd.DataFrame, weeks: list[int]) -> dict:
    first = set(pd.read_parquet(data / "first_assignments.parquet", columns=["user_id"])["user_id"])
    test = set(online["user_id"])
    monitored = set()
    for w in weeks:
        monitored |= set(pd.read_parquet(data / f"week{w}_assignments.parquet", columns=["user_id"])["user_id"])
    kept = refreshed[refreshed["user_id"].isin(test)].merge(
        online[["user_id", "coupon_order_share_28d"]], on="user_id", suffixes=("", "_before"))
    same = (kept["coupon_order_share_28d"] - kept["coupon_order_share_28d_before"]).abs().le(1e-12)
    return {"first_and_test": len(first & test), "test_and_monitoring": len(test & monitored),
            "first_and_monitoring": len(first & monitored), "refreshed_from_test": int(len(kept)),
            "coupon_share_unchanged": int(same.sum()), "refreshed_cutoff": str(refreshed["snapshot_time"].iloc[0])
            if "snapshot_time" in refreshed and len(refreshed) else None,
            "saved_fields": [f for f in HISTORY_FIELDS if f in refreshed.columns]}
