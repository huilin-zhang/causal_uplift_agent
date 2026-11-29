"""Synthetic food delivery customers, coupon delivery and order history for coupon_30d_retention."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy.special import expit

from app.agents.contracts import RoundSpec, SimulatedRetentionEffect, SimulatedTrueEffect, Trial

RATES = np.array([0, 5, 15, 25])
NO_HISTORY_SPEND = 25.0  # average spend per order used for customers with no order history
CITY_TIME_ZONE = "America/New_York"
ZONES = np.array([f"Z{i:02d}" for i in range(1, 13)])
CHANNELS = np.array(["organic", "paid_search", "referral", "social"])
DAYS = np.array(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
RETENTION_DAYS = 30  # 30-day reorder window, counted from the first completed campaign order
POST_DAYS = (30, 60, 90)  # post-campaign order-rate windows start after day 30 and end at day 60 or 90
REVENUE_SHARE, REVENUE_FEES, VARIABLE_COST = 0.30, 11.00, 6.00  # per completed order, before discounts
CANCEL, PARTIAL_REFUND, FULL_REFUND = 0.02, 0.020, 0.005
RESTAURANTS_PER_ZONE, COURIERS_PER_ZONE = 25, 15  # ids are local to a delivery zone
PAYMENT_METHODS = (np.array(["credit_card", "debit_card", "digital_wallet", "gift_card_or_credit"]), [0.50, 0.22, 0.23, 0.05])
DEVICE_CATEGORIES = (np.array(["ios_app", "android_app", "mobile_web", "desktop_web"]), [0.45, 0.38, 0.09, 0.08])
DELIVERY_FEES = (np.array([0.0, 1.99, 2.99, 3.99, 4.99]), [0.10, 0.20, 0.30, 0.25, 0.15])
ITEM_CATEGORIES, ITEM_WEIGHTS = np.array(["main", "side", "drink", "dessert"]), np.array([3.0, 1.2, 0.8, 1.0])
EXTRA_CAMPAIGN_ORDERS = 0.16  # mean number of further completed orders by a customer who orders during the campaign
HISTORY_STREAM = 9  # key of the order-history random stream, [seed, 0, 9]; no other stream uses it
SPLIT_HOURS = 672  # post-campaign orders are drawn in spans that end at 28 days and at the end of the 30-day window
# Columns the plan may name as `primary_column` / `long_column`, and the window (hours after assignment past the
# campaign) each needs before it is complete.
PRIMARY_COLUMNS = {"ordered": 0, "order_and_reorder_30d": 24 * RETENTION_DAYS}
LONG_COLUMNS = {"orders_in_28_days": None, "ordered_31_60d": 24 * POST_DAYS[1], "ordered_31_90d": 24 * POST_DAYS[2]}


def threshold(spend: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """Spend level: average spend rounded up to the next $5, at least $15; $25 without order history."""
    return np.where(orders > 0, np.maximum(15, np.ceil(spend / 5) * 5), 25).astype(int)


def average_spend(snapshot: pd.DataFrame) -> np.ndarray:
    """Average historical spend per order, or $25 when the customer has no order history."""
    return np.where(snapshot["orders_90d"].to_numpy() > 0, snapshot["subtotal_mean_90d"].to_numpy(),
                    NO_HISTORY_SPEND)


def discounts(spend: np.ndarray, rates: np.ndarray = RATES) -> np.ndarray:
    # Discount is average spend × rate in US dollars, rounded half-up to the cent. Control gets $0.
    cents = np.round(np.asarray(spend, dtype=float) * 100).astype(int)
    return np.where(rates == 0, 0, (cents[:, None] * rates + 50) // 100 / 100)


class CouponSimulator:
    def __init__(self, spec: RoundSpec):
        self.spec = spec
        self.effects = spec.simulated_true_effect or SimulatedTrueEffect()
        self.retention = spec.simulated_retention_effect or SimulatedRetentionEffect()
        self.campaign_hours = spec.treatment_hours
        self.time_zone = spec.city_time_zone or CITY_TIME_ZONE
        self.primary_column = spec.primary_column or "ordered"
        self.long_column = spec.long_column or "orders_in_28_days"
        if self.primary_column not in PRIMARY_COLUMNS or self.long_column not in LONG_COLUMNS:
            raise ValueError(f"The simulator produces primary columns {sorted(PRIMARY_COLUMNS)} and long columns "
                             f"{sorted(LONG_COLUMNS)}.")
        if not 0 < self.campaign_hours < SPLIT_HOURS:
            raise ValueError("The simulated campaign must be shorter than 28 days.")
        need_long = LONG_COLUMNS[self.long_column]
        need_long = SPLIT_HOURS if need_long is None else self.campaign_hours + need_long
        if (spec.primary_hours < self.campaign_hours + PRIMARY_COLUMNS[self.primary_column]
                or spec.long_hours < need_long):
            raise ValueError("primary_hours or long_hours ends before the outcome it names is complete.")

    def snapshot(self, stage: str, n: int, seed: int, cutoff: pd.Timestamp,
                 previous: pd.DataFrame | None = None) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        code = {"first": 1, "online": 2, "refresh": 3, "week": 4}[stage]
        lifecycle = rng.choice(["new", "dormant", "active"], n, p=[0.25, 0.25, 0.50])
        new, dormant = lifecycle == "new", lifecycle == "dormant"
        orders = np.where(new, 0, rng.poisson(np.where(dormant, 1.4, 6.0)))
        previous_28 = rng.binomial(orders, np.where(dormant, 0, 0.45))
        previous_7 = rng.binomial(previous_28, 0.26)
        subtotal = np.clip(rng.normal(28, 9, n), 9, 55).round(2)
        mean = np.where(orders > 0, subtotal, 0)
        limits = threshold(mean, orders)
        recency = np.select([previous_7 > 0, previous_28 > 0, orders > 0],
                            [rng.integers(1, 8, n), rng.integers(8, 29, n), rng.integers(29, 91, n)], default=91)
        active_days = rng.binomial(7, np.where(new, 0.44, np.where(dormant, 0.22, 0.58)))
        df = pd.DataFrame({
            "user_id": (cutoff.toordinal() * 10 + code) * 1_000_000 + np.arange(n),
            "account_days": np.where(new, rng.integers(1, 30, n), rng.integers(30, 1500, n)),
            "lifetime_orders": orders + rng.poisson(np.where(new, 0, np.where(dormant, 2, 8))),
            "order_recency_days": recency, "orders_7d": previous_7, "orders_28d": previous_28,
            "orders_90d": orders, "subtotal_mean_90d": mean,
            "subtotal_median_90d": np.where(orders, np.maximum(0, subtotal + rng.normal(0, 2, n)), 0),
            "threshold_hit_share": np.round(np.where(orders, rng.beta(3, 5, n), 0), 3),
            "active_days_7d": active_days,
            "coupon_order_share_28d": np.where(previous_28 > 0, rng.beta(2, 5, n), 0),
            "member": rng.binomial(1, np.where(new, 0.06, 0.22)),
            "threshold_usd": limits, "lifecycle": lifecycle,
            "prior_order_count_90d": np.select([orders == 0, orders <= 2],
                                               ["0 orders", "1–2 orders"], default="3+ orders"),
            "threshold_band": np.minimum(limits, 40),
            "prior_delivery_count": np.zeros(n, dtype=int),
            "days_since_delivery": np.full(n, 365),
        })
        # Descriptive customer fields come from a second stream, so the columns above match earlier releases.
        extra = np.random.default_rng([seed, 1])
        history = orders > 0
        hours = np.select([extra.random(n) < 0.35, extra.random(n) < 0.85],
                          [extra.integers(11, 14, n), extra.integers(17, 21, n)], default=extra.integers(21, 24, n))
        lifetime = df["lifetime_orders"].to_numpy()
        df = df.assign(
            signup_channel=extra.choice(CHANNELS, n, p=[0.45, 0.25, 0.15, 0.15]),
            delivery_zone=extra.choice(ZONES, n),
            usual_order_day_of_week=np.where(history, extra.choice(DAYS, n, p=[.11, .11, .12, .13, .18, .19, .16]),
                                             "none"),
            usual_order_time=np.where(history, pd.Series(hours).map("{:02d}:00".format).to_numpy(), "none"),
            prior_cancellation_count=extra.poisson(0.02 * lifetime),
            prior_refund_count=extra.poisson(0.03 * lifetime),
            prior_support_ticket_count=extra.poisson(0.02 + 0.04 * lifetime),
        )
        if stage == "refresh" and previous is not None:
            carried = previous.sample(n=int(0.9 * n), random_state=seed).copy()
            # Simulate new activity between cutoffs and retain known exposure history.
            carried["active_days_7d"] = np.clip(carried["active_days_7d"] + rng.integers(-1, 2, len(carried)), 0, 7)
            delivered = carried["delivered"].eq(True) & carried["delivered_time"].le(cutoff)
            carried["prior_delivery_count"] += delivered.astype(int)
            carried.loc[delivered, "days_since_delivery"] = (cutoff - carried.loc[delivered, "delivered_time"]).dt.days
            df = pd.concat([carried[df.columns], df.iloc[:n - len(carried)]], ignore_index=True)
        # Collapse only the low-volume new-user combinations by construction (new users start at $25).
        df["stratum"] = df["threshold_band"].astype(str) + ":" + df["lifecycle"]
        # The campaign starts at the assignment cutoff and lasts the primary window (7 days).
        end = cutoff + pd.Timedelta(hours=self.campaign_hours)
        local_start, local_last = (t.tz_convert(self.time_zone) if t.tzinfo else t.tz_localize(self.time_zone)
                                   for t in (cutoff, end - pd.Timedelta(seconds=1)))
        df["snapshot_time"] = cutoff
        df["campaign_window"] = f"{local_start:%Y-%m-%d}/{local_last:%Y-%m-%d}"
        df["campaign_start_time"], df["campaign_end_time"], df["city_time_zone"] = cutoff, end, self.time_zone
        df["feature_time"] = cutoff - pd.Timedelta(hours=2)
        df["available_time"] = cutoff - pd.Timedelta(hours=1)
        return df

    def screening(self, n: int, seed: int) -> dict[str, int]:
        """Simulated upstream exclusions before the eligible snapshot. Counts only; excluded users are not modeled."""
        rng = np.random.default_rng(seed)
        return {"Opted out of promotional offers": int(rng.binomial(n, 0.031)),
                "Account under fraud or payment review": int(rng.binomial(n, 0.004)),
                "Outside supported delivery regions": int(rng.binomial(n, 0.012)),
                "Active in another coupon experiment": int(rng.binomial(n, 0.018))}

    def history(self, snapshot: pd.DataFrame, seed: int, cutoff: pd.Timestamp,
                activity_at: tuple[pd.Timestamp, ...] = ()) -> dict[str, pd.DataFrame]:
        """Completed orders before the snapshot cutoff, back-filled so the snapshot's order counts hold exactly.

        The snapshot draws counts (orders_7d ⊂ orders_28d ⊂ orders_90d ⊂ lifetime_orders) and a recency band
        but no order times. This places each count's orders at uniform times inside its band, the most recent
        one on the snapshot's order_recency_days, and never before signup. It uses its own random stream, so
        no other column or table changes. Returns the order log, the users (signup time, member) and the
        app-activity counts (active_days_7d) at the cutoff and at each time in `activity_at`.
        See data_generation.md, "Order history before the campaign".
        """
        rng = np.random.default_rng([seed, 0, HISTORY_STREAM])
        n = len(snapshot)
        users = snapshot["user_id"].to_numpy()
        o7, o28, o90 = (snapshot[c].to_numpy().astype(int) for c in ("orders_7d", "orders_28d", "orders_90d"))
        older = snapshot["lifetime_orders"].to_numpy().astype(int) - o90
        recency = snapshot["order_recency_days"].to_numpy().astype(float)
        signup = snapshot["account_days"].to_numpy().astype(float)
        # Bands in days before the cutoff: (0, 7], (7, 28], (28, 90] and older. Orders stay after signup; a user
        # whose older orders cannot fit (account under 90 days) is given 90–120 days, and signup moves back below.
        counts = np.stack([o7, o28 - o7, o90 - o28, older], axis=1)
        low = np.array([0.0, 7.0, 28.0, 90.0])
        high = np.stack([np.full(n, 7.0), np.full(n, 28.0), np.clip(signup, 28, 90),
                         np.where(signup > 90, signup, 120.0)], axis=1)
        has = counts[:, :3] > 0
        anchor_band = np.where(has.any(axis=1), has.argmax(axis=1), -1)
        anchor_age = recency - rng.random(n)  # in (recency − 1, recency], so the recency in days is exact
        owners, ages = [], []
        for band in range(4):
            idx = np.repeat(np.arange(n), counts[:, band])
            anchored = anchor_band[idx] == band
            first = anchored & np.r_[True, idx[1:] != idx[:-1]]
            lo = np.where(anchored, anchor_age[idx], low[band])
            hi = np.maximum(high[idx, band], lo)
            age = np.where(first, anchor_age[idx], lo + rng.random(len(idx)) * (hi - lo))
            owners.append(idx)
            ages.append(age)
        owner, age = np.concatenate(owners), np.concatenate(ages)
        oldest = np.zeros(n)
        np.maximum.at(oldest, owner, age)
        signup_days = np.maximum(signup, np.floor(oldest) + 1)  # moved back only when an order predates signup
        # Order attributes from the user's own levels; users without a 90-day average get a typical spend.
        mean = snapshot["subtotal_mean_90d"].to_numpy()
        spend = np.where(mean > 0, mean, np.clip(rng.normal(28, 9, n), 9, 55))
        coupon_p = snapshot["coupon_order_share_28d"].to_numpy()
        coupon_p = np.where(coupon_p > 0, coupon_p, rng.beta(2, 5, n))
        hit_p = snapshot["threshold_hit_share"].to_numpy()
        hit_p = np.where(hit_p > 0, hit_p, rng.beta(3, 5, n))
        m = len(owner)
        subtotal = np.clip(rng.normal(spend[owner], 0.2 * spend[owner]), 0.5 * spend[owner], 2 * spend[owner]).round(2)
        completed = (cutoff - pd.to_timedelta(age, unit="D")).floor("s")
        log = pd.DataFrame({"user_id": users[owner], "order_completed_time": completed,
                            "order_subtotal_usd": subtotal, "coupon_used": rng.random(m) < coupon_p[owner],
                            "threshold_hit": rng.random(m) < hit_p[owner]})
        log["order_placed_time"] = log["order_completed_time"] - pd.to_timedelta(rng.uniform(25, 60, m), unit="min").floor("s")
        log = log.sort_values(["user_id", "order_completed_time"], kind="stable").reset_index(drop=True)
        # History ids count down from <user_id>999, so they never meet the campaign ids, which count up from 000.
        log.insert(0, "order_id", log["user_id"] * 1000 + 999 - log.groupby("user_id").cumcount())
        log["order_status"], log["is_qualifying_order"] = "completed", True
        log["record_available_time"] = log["order_completed_time"] + pd.Timedelta(hours=24)
        people = pd.DataFrame({"user_id": users, "signup_time": cutoff - pd.to_timedelta(signup_days, unit="D"),
                               "member": snapshot["member"].to_numpy()})
        # App activity at earlier times: the days with an order in the 7 days before, or a fresh lifecycle draw if
        # larger. It uses the cutoff's lifecycle, which is known only at the cutoff (stated in data_generation.md).
        life = snapshot["lifecycle"].to_numpy()
        p_active = np.where(life == "new", 0.44, np.where(life == "dormant", 0.22, 0.58))
        activity = [pd.DataFrame({"user_id": users, "activity_time": cutoff,
                                  "active_days_7d": snapshot["active_days_7d"].to_numpy()})]
        for at in activity_at:
            lag = (cutoff - at) / pd.Timedelta(days=1)
            before = age - lag
            recent = (before > 0) & (before <= 7)
            days = pd.Series(np.floor(before[recent])).groupby(owner[recent]).nunique()
            order_days = np.zeros(n, dtype=int)
            order_days[days.index.to_numpy()] = days.to_numpy()
            drawn = rng.binomial(7, p_active)
            activity.append(pd.DataFrame({"user_id": users, "activity_time": at,
                                          "active_days_7d": np.where(signup_days > lag, np.maximum(order_days, drawn), 0)}))
        return {"orders": log, "users": people, "activity": pd.concat(activity, ignore_index=True)}

    def limits(self, snapshot: pd.DataFrame) -> np.ndarray:
        spend = average_spend(snapshot)
        if not (np.isfinite(spend).all() and (spend > 0).all()):
            raise ValueError("Average spend per order must be positive for every customer.")
        return discounts(spend)

    def _probabilities(self, snapshot: pd.DataFrame) -> np.ndarray:
        return np.clip(self._base(snapshot)[:, None] + self._curves(snapshot), 0.001, 0.999)

    @staticmethod
    def _base(snapshot: pd.DataFrame) -> np.ndarray:
        signal = (-1.8 + 0.41 * snapshot["active_days_7d"] + 0.26 * np.log1p(snapshot["orders_28d"])
                  - 0.44 * snapshot["lifecycle"].eq("dormant") - 0.65 * snapshot["lifecycle"].eq("new")
                  + 0.35 * snapshot["member"])
        return expit(signal.to_numpy())

    def _curves(self, snapshot: pd.DataFrame) -> np.ndarray:
        # Susceptibility and natural ordering have different drivers.
        responsive = (snapshot["active_days_7d"].between(2, 4).to_numpy() &
                      (snapshot["coupon_order_share_28d"].to_numpy() > 0.20))
        low_engagement = snapshot["active_days_7d"].le(1).to_numpy()
        stretch = (snapshot["threshold_usd"].to_numpy() >= 35)
        effects = self.effects
        response = (effects.base_lift + effects.responsive_lift * responsive
                    - effects.low_engagement_penalty * low_engagement - effects.high_threshold_penalty * stretch)
        return np.column_stack([
            np.zeros(len(response)), effects.coupon_5_multiplier * response, response,
            effects.coupon_25_multiplier * response - effects.coupon_25_high_threshold_penalty * stretch,
        ])

    def order_truth(self, snapshot: pd.DataFrame) -> np.ndarray:
        """Probability of a completed campaign order, per assigned arm, after delivery failures."""
        delivered = self._probabilities(snapshot)
        return delivered[:, :1] + self.effects.delivery_probability * (delivered - delivered[:, :1])

    def truth(self, snapshot: pd.DataFrame) -> np.ndarray:
        """Expected value of the pipeline's primary outcome (`primary_column`), per assigned arm."""
        if self.primary_column == "ordered":
            return self.order_truth(snapshot)
        # order_and_reorder_30d: P(campaign order | received arm) × P(second order within 30 days | ordered, arm),
        # mixed over delivery failure, which leaves the customer on no coupon.
        joint = self._probabilities(snapshot) * self.reorder_probability(snapshot)
        return joint[:, :1] + self.effects.delivery_probability * (joint - joint[:, :1])

    def reorder_probability(self, snapshot: pd.DataFrame) -> np.ndarray:
        """P(another completed order within 30 days of the first campaign order | ordered), per received arm.

        Exact for the simulator: further campaign orders always count; post-campaign orders count if placed within
        30 days of the first completion. With Z ~ Gamma(k), P(no post-campaign order) = (1 + a/k)^-k, where a is
        the expected count in the window. The first order's time is averaged with Gauss–Legendre nodes.
        """
        hours, k = self.campaign_hours, self.retention.heterogeneity_shape
        window = 24 * RETENTION_DAYS
        nodes, weights = np.polynomial.legendre.leggauss(32)
        first = (nodes + 1) / 2 * (hours - 1)  # first placed hour, uniform on (0, hours - 1)
        weights = weights / 2
        # Expected-days factor: all of [hours, 672) plus the part of [672, hours + 30 days) before first + 30 days.
        days = (SPLIT_HOURS - hours + np.clip(first + window - SPLIT_HOURS, 0, hours + window - SPLIT_HOURS)) / 24
        rate = (self.organic_rate(snapshot)[:, None] * self.retention_multipliers(snapshot) / 30)[:, :, None]
        none_after = ((1 + rate * days / k) ** -k * weights).sum(axis=2)
        return 1 - np.exp(-EXTRA_CAMPAIGN_ORDERS) * none_after

    def organic_rate(self, snapshot: pd.DataFrame) -> np.ndarray:
        """Expected completed orders in the 30 days after the campaign without a coupon (before Z)."""
        r = self.retention
        return np.exp(r.intercept + r.orders_90d_weight * np.log1p(snapshot["orders_90d"].to_numpy())
                      + r.orders_28d_weight * np.log1p(snapshot["orders_28d"].to_numpy())
                      + r.member_weight * snapshot["member"].to_numpy())

    def retention_multipliers(self, snapshot: pd.DataFrame) -> np.ndarray:
        """Factor on the post-campaign order rate for each received arm (one column per action)."""
        r = self.retention
        established = snapshot["lifecycle"].eq("active").to_numpy()
        change = r.carryover_lift + np.where(established, -r.established_pull_forward, r.new_customer_habit_lift)
        scale = np.array([0, r.coupon_5_multiplier, 1, r.coupon_25_multiplier])
        return np.maximum(1 + change[:, None] * scale, 0)

    def retention_truth(self, snapshot: pd.DataFrame) -> np.ndarray:
        """Expected completed orders in the 30 days after the campaign, per assigned arm, after delivery failures."""
        lift = self.retention_multipliers(snapshot)
        return self.organic_rate(snapshot)[:, None] * (1 + self.effects.delivery_probability * (lift - 1))

    def observe(self, snapshot: pd.DataFrame, assignments: pd.DataFrame, seed: int) -> Trial:
        rng = np.random.default_rng(seed)
        rows = snapshot.set_index("user_id", drop=False).loc[assignments["user_id"]]
        actions = assignments["action"].to_numpy()
        n = len(rows)
        delivered = (actions != 0) & (rng.random(n) < self.effects.delivery_probability)
        shown = delivered & (rng.random(n) < 0.78)
        claimed = shown & (rng.random(n) < 0.75)
        actual = np.where(delivered, actions, 0)
        probabilities = self._probabilities(rows)
        orderer = rng.random(n) < probabilities[np.arange(n), actual]
        orders = orderer * (1 + rng.poisson(EXTRA_CAMPAIGN_ORDERS, n))
        redeemed = claimed & orderer & (rng.random(n) < (0.35 + 0.4 * rows["threshold_hit_share"].to_numpy()))
        amount = self.limits(rows)[np.arange(n), actions]
        cost = amount * redeemed
        # Post-campaign orders: the customer's own rate (organic rate × Z) times the retention factor of the
        # coupon actually received. `later_rate` is completed orders per day in the 30 days after the campaign.
        shape = self.retention.heterogeneity_shape
        frailty = rng.gamma(shape, 1 / shape, n)
        lift = self.retention_multipliers(rows)[np.arange(n), actual]
        later_rate = self.organic_rate(rows) * frailty * lift / 30
        orders_28 = orders + rng.poisson((SPLIT_HOURS - self.campaign_hours) / 24 * later_rate)
        checkout_error = rng.random(n) < 0.008
        assignments = assignments.copy()
        start = pd.DatetimeIndex(assignments["assigned_time"])
        user_id = rows["user_id"].to_numpy()
        coupon_id = pd.Series(np.char.add(user_id.astype(str), np.char.add("-", actions.astype(str)))).where(
            delivered).to_numpy()
        # On days 31–90 after the campaign the rate falls to later_rate_ratio and only `persistence` of the
        # coupon's change remains.
        r = self.retention
        after_rate = (self.organic_rate(rows) * frailty * (1 + r.persistence * (lift - 1)) * r.later_rate_ratio / 30)
        orders_log, tickets, users = self._orders(rows, start, orders, orders_28 - orders, later_rate, after_rate,
                                                  redeemed, amount, coupon_id, np.random.default_rng([seed, 1]))
        coupon_order = orders_log[orders_log["coupon_id"].notna()].set_index("user_id")
        deliveries = assignments[["user_id"]].assign(
            delivered=delivered, delivered_time=(assignments["assigned_time"] + pd.Timedelta(minutes=1)).where(delivered),
            actual_action=actual, shown=shown, claimed=claimed, redeemed=redeemed, cost=cost,
            coupon_id=coupon_id, coupon_amount_usd=amount,
            coupon_redeemed_time=coupon_order["order_completed_time"].reindex(user_id).to_numpy(),
            order_id=coupon_order["order_id"].reindex(user_id).astype("Int64").to_numpy())
        windows = self.spec
        lag = pd.Timedelta(hours=windows.label_lag_hours)
        campaign = pd.Timedelta(hours=self.campaign_hours)
        users = {"ordered": orderer.astype(int), "orders_in_28_days": orders_28, **users}
        # The plan's primary_column and long_column become the pipeline's `outcome` and `long_outcome`.
        outcomes = assignments[["user_id"]].assign(
            outcome=users[self.primary_column], orders=orders, long_outcome=users[self.long_column],
            gross_value=users["revenue"] - users["variable_cost"],
            checkout_error=checkout_error,
            cancel_or_refund=(users["canceled_orders"] > 0) | (users["refunded_orders"] > 0),
            **users,
            outcome_window_end_time=assignments["assigned_time"] + pd.Timedelta(hours=windows.primary_hours),
            primary_available_time=assignments["assigned_time"] + pd.Timedelta(hours=windows.primary_hours) + lag,
            long_available_time=assignments["assigned_time"] + pd.Timedelta(hours=windows.long_hours) + lag,
            retention_available_time=assignments["assigned_time"] + campaign + pd.Timedelta(days=RETENTION_DAYS) + lag,
            post_campaign_available_time=assignments["assigned_time"] + campaign + pd.Timedelta(days=POST_DAYS[-1]) + lag)
        # Order details (restaurant, courier, timeline, payment, device, fee, tip, items) use their own random
        # stream and change no outcome.
        orders_log, order_items = self._order_details(orders_log, rows, np.random.default_rng([seed, 2]))
        return Trial(assignments, deliveries, outcomes,
                     {"orders": orders_log, "support_tickets": tickets, "order_items": order_items})

    def _orders(self, rows: pd.DataFrame, start: pd.DatetimeIndex, campaign_orders: np.ndarray,
                orders_7_28: np.ndarray, later_rate: np.ndarray, after_rate: np.ndarray, redeemed: np.ndarray,
                amount: np.ndarray, coupon_id: np.ndarray,
                rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
        """Order log, support tickets and per-user campaign and retention summaries.

        Times are hours after assignment. Completed campaign orders match `orders`, and completed orders in the
        first 28 days match `long_outcome`. The log runs to 90 days after the campaign ends.
        """
        n, hours = len(rows), self.campaign_hours
        end_30, end_long = hours + 24 * RETENTION_DAYS, hours + 24 * POST_DAYS[-1]
        orders_28_30 = rng.poisson(later_rate * (end_30 - SPLIT_HOURS) / 24)
        orders_after = rng.poisson(after_rate * (end_long - end_30) / 24)
        first = rng.uniform(0, hours - 1, n)
        segments = [  # (users, placed hour) for completed orders
            (np.flatnonzero(campaign_orders > 0), first[campaign_orders > 0]),
            (np.repeat(np.arange(n), np.maximum(campaign_orders - 1, 0)), None),
            (np.repeat(np.arange(n), orders_7_28), rng.uniform(hours, SPLIT_HOURS, orders_7_28.sum())),
            (np.repeat(np.arange(n), orders_28_30), rng.uniform(SPLIT_HOURS, end_30, orders_28_30.sum())),
            (np.repeat(np.arange(n), orders_after), rng.uniform(end_30, end_long, orders_after.sum())),
        ]
        extra = segments[1][0]
        segments[1] = (extra, first[extra] + rng.random(len(extra)) * (hours - 1 - first[extra]))
        user = np.concatenate([s[0] for s in segments])
        placed = np.concatenate([s[1] for s in segments])
        is_first = np.zeros(len(user), bool)
        is_first[:len(segments[0][0])] = True
        completed = placed + rng.uniform(25, 60, len(user)) / 60
        # A canceled attempt sometimes comes shortly before a completed order. It does not count as an order.
        canceled = np.flatnonzero(rng.random(len(user)) < CANCEL)
        cancel_user = user[canceled]
        cancel_placed = np.maximum(placed[canceled] - rng.uniform(10, 40, len(canceled)) / 60, 0.01)
        status = np.r_[np.full(len(user), "completed"), np.full(len(canceled), "canceled")]
        user = np.r_[user, cancel_user]
        placed = np.r_[placed, cancel_placed]
        is_first = np.r_[is_first, np.zeros(len(canceled), bool)]
        done = status == "completed"
        spend = average_spend(rows)[user]
        subtotal = np.clip(rng.normal(spend, 0.2 * spend), 0.5 * spend, 2 * spend).round(2)
        refund_draw = rng.random(len(user))
        refund = np.where(~done, "none", np.where(refund_draw < FULL_REFUND, "full",
                                                  np.where(refund_draw < FULL_REFUND + PARTIAL_REFUND, "partial",
                                                           "none")))
        refund_usd = np.select([refund == "full", refund == "partial"], [subtotal, (0.3 * subtotal).round(2)], 0)
        coupon_used = is_first & redeemed[user]
        coupon_cost = np.where(coupon_used, amount[user], 0)
        cancel_at = placed + rng.uniform(2, 15, len(user)) / 60
        refund_at = np.r_[completed, np.zeros(len(canceled))] + rng.uniform(1, 48, len(user))
        completed = np.r_[completed, np.full(len(canceled), np.nan)]
        hour = pd.to_timedelta(1, unit="h")
        base = start[user]
        placed_at = base + hour * placed
        completed_at = pd.Series(base + hour * np.nan_to_num(completed)).where(done)
        local = placed_at.tz_convert(self.time_zone) if placed_at.tz is not None else placed_at
        # numpy formats dates far faster than DatetimeIndex.strftime.
        minute = np.datetime_as_string(local.tz_localize(None).to_numpy().astype("datetime64[m]"))
        local_date, local_time = minute.astype("U10"), np.char.ljust(np.char.partition(minute, "T")[:, 2], 5)
        zone = rows["delivery_zone"].to_numpy()[user]
        context = self._context(local.normalize().tz_localize(None), zone)
        user_id = rows["user_id"].to_numpy()
        log = pd.DataFrame({
            "user_id": user_id[user], "order_placed_time": placed_at, "order_completed_time": completed_at.to_numpy(),
            "order_date": local_date, "local_date": local_date, "local_time": local_time, "order_status": status, "is_qualifying_order": done,
            "in_campaign": placed < hours, "is_canceled": ~done,
            "canceled_time": pd.Series(base + hour * cancel_at).where(~done).to_numpy(),
            "refund_status": refund, "refunded_time": pd.Series(base + hour * refund_at).where(refund != "none").to_numpy(),
            "refund_amount_usd": refund_usd, "order_subtotal_usd": subtotal,
            "coupon_id": np.where(coupon_used, coupon_id[user], None),
            "platform_revenue_before_discounts": np.where(done, (REVENUE_SHARE * subtotal + REVENUE_FEES).round(2), 0),
            "platform_funded_coupon_cost": coupon_cost,
            "variable_order_cost": np.where(done, VARIABLE_COST + refund_usd, 0),
            "delivery_zone": zone, **context,
            "_user": user, "_placed": placed, "_completed": completed, "_first": is_first,
        }).sort_values(["user_id", "order_placed_time"], kind="stable").reset_index(drop=True)
        log["order_id"] = log["user_id"] * 1000 + log.groupby("user_id").cumcount()
        log["record_available_time"] = (log[["order_completed_time", "canceled_time", "refunded_time"]].max(axis=1)
                                      + pd.Timedelta(hours=self.spec.label_lag_hours))
        summary = self._summaries(log, n, hours, end_30)
        tickets = self._tickets(rows, start, summary, rng)
        summary["manual_tickets"] = np.bincount(tickets["_user"][tickets["handled_by_human"]], minlength=n)
        log = log.drop(columns=["_user", "_placed", "_completed", "_first"])
        return log[["order_id", *[c for c in log.columns if c != "order_id"]]], tickets.drop(columns="_user"), summary

    @staticmethod
    def _summaries(log: pd.DataFrame, n: int, hours: int, end_30: int) -> dict[str, np.ndarray]:
        user, done, campaign = log["_user"].to_numpy(), log["is_qualifying_order"].to_numpy(), log["in_campaign"].to_numpy()
        completed = log["_completed"].to_numpy()
        first_done = np.full(n, np.nan)
        first_rows = log["_first"].to_numpy()
        first_done[user[first_rows]] = completed[first_rows]
        first_placed = np.full(n, np.nan)
        first_placed[user[first_rows]] = log["_placed"].to_numpy()[first_rows]
        since_first = completed - first_done[user]
        # A second order is a completed order placed after the first one; it counts if it completes within the window.
        later = done & ~first_rows & (log["_placed"].to_numpy() > first_placed[user])

        def any_order(mask: np.ndarray) -> np.ndarray:
            return np.bincount(user[mask], minlength=n) > 0

        def total(column: str, mask: np.ndarray) -> np.ndarray:
            return np.bincount(user[mask], weights=log[column].to_numpy()[mask], minlength=n).round(2)

        ordered = ~np.isnan(first_done)
        first_at = log.loc[first_rows, ["_user", "order_completed_time"]].set_index("_user")["order_completed_time"]
        return {
            "first_order_time": first_at.reindex(np.arange(n)).to_numpy(),
            "placed_orders": np.bincount(user[campaign], minlength=n),
            "canceled_orders": np.bincount(user[campaign & ~done], minlength=n),
            "refunded_orders": np.bincount(user[campaign & done & log["refund_status"].ne("none").to_numpy()],
                                           minlength=n),
            "reorder_7d": np.where(ordered, any_order(later & (since_first <= 24 * 7)), np.nan),
            "reorder_30d": np.where(ordered, any_order(later & (since_first <= 24 * RETENTION_DAYS)), np.nan),
            "order_and_reorder_30d": (ordered & any_order(later & (since_first <= 24 * RETENTION_DAYS))).astype(int),
            "ordered_31_60d": any_order(done & (completed > end_30) & (completed <= hours + 24 * POST_DAYS[1])).astype(int),
            "ordered_31_90d": any_order(done & (completed > end_30) & (completed <= hours + 24 * POST_DAYS[2])).astype(int),
            "revenue": total("platform_revenue_before_discounts", campaign & done),
            "variable_cost": total("variable_order_cost", campaign & done),
        }

    def _tickets(self, rows: pd.DataFrame, start: pd.DatetimeIndex, summary: dict, rng: np.random.Generator):
        """Support tickets opened during the campaign. Problem orders raise the chance of a ticket."""
        problems = (summary["canceled_orders"] > 0) | (summary["refunded_orders"] > 0)
        count = rng.poisson(0.01 + 0.02 * summary["placed_orders"] + 0.25 * problems)
        user = np.repeat(np.arange(len(rows)), count)
        opened = rng.uniform(0, self.campaign_hours, len(user))
        user_id = rows["user_id"].to_numpy()[user]
        frame = pd.DataFrame({"user_id": user_id, "ticket_opened_time": start[user] + pd.to_timedelta(opened, unit="h"),
                              "handled_by_human": rng.random(len(user)) < 0.45, "_user": user})
        frame = frame.sort_values(["user_id", "ticket_opened_time"], kind="stable").reset_index(drop=True)
        frame.insert(0, "ticket_id", frame["user_id"] * 100 + frame.groupby("user_id").cumcount())
        frame["record_available_time"] = frame["ticket_opened_time"] + pd.Timedelta(hours=self.spec.label_lag_hours)
        return frame

    @staticmethod
    def _order_details(log: pd.DataFrame, rows: pd.DataFrame,
                       rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Descriptive fields for every order in the log, and the order's item lines. No outcome uses them.

        Only completed orders reach a courier, so canceled orders have no kitchen or courier times, no courier,
        no delivery fee and no tip. Item prices add up to `order_subtotal_usd` to the cent.
        """
        n = len(log)
        done = log["is_qualifying_order"].to_numpy()
        zone = log["delivery_zone"].to_numpy().astype(str)
        popularity = 1 / np.arange(1, RESTAURANTS_PER_ZONE + 1)
        restaurant = rng.choice(RESTAURANTS_PER_ZONE, n, p=popularity / popularity.sum()) + 1
        courier = rng.integers(1, COURIERS_PER_ZONE + 1, n)
        number = lambda ids: np.char.zfill(ids.astype(str), 2)  # noqa: E731
        restaurant_id = np.char.add(np.char.add(zone, "-R"), number(restaurant))
        # Timeline inside the placed-to-completed span: accepted, prep started, food ready, courier pickup.
        placed, completed = log["order_placed_time"], log["order_completed_time"]
        minutes = (completed - placed).dt.total_seconds().to_numpy() / 60
        cut = np.cumsum(rng.dirichlet([0.6, 0.6, 4.0, 1.5, 2.5], n), axis=1)[:, :4]
        stages = {name: (placed + pd.to_timedelta(cut[:, i] * minutes, unit="m")).where(done) for i, name in
                  enumerate(["restaurant_accepted_time", "prep_started_time", "food_ready_time", "courier_pickup_time"])}
        member = rows["member"].reindex(log["user_id"].to_numpy()).to_numpy() == 1
        fee = rng.choice(DELIVERY_FEES[0], n, p=DELIVERY_FEES[1])
        free = member & (rng.random(n) < 0.7)
        tipped = done & (rng.random(n) < 0.8)
        subtotal = log["order_subtotal_usd"].to_numpy()
        tip = np.where(tipped, (subtotal * rng.uniform(0.10, 0.25, n)).round(2), 0.0)
        # Items: the first line is a main dish; the price of each line is its share of the subtotal.
        count = np.clip(1 + rng.poisson(1.3, n), 1, 6)
        order = np.repeat(np.arange(n), count)
        line = np.arange(len(order)) - np.repeat(np.cumsum(count) - count, count)
        category = rng.choice(len(ITEM_CATEGORIES), len(order), p=[0.3, 0.3, 0.3, 0.1])
        category[line == 0] = 0
        weight = ITEM_WEIGHTS[category] * rng.lognormal(0, 0.3, len(order))
        cents = np.round(subtotal * 100).astype(int)
        line_cents = np.floor(weight / np.bincount(order, weights=weight, minlength=n)[order] * cents[order]).astype(int)
        line_cents[line == 0] += cents - np.rint(np.bincount(order, weights=line_cents, minlength=n)).astype(int)
        item_id = np.char.add(np.char.add(restaurant_id[order], "-"), np.char.add(
            np.array(["M", "S", "D", "T"])[category], rng.integers(1, 9, len(order)).astype(str)))
        items = pd.DataFrame({"order_id": log["order_id"].to_numpy()[order], "line_number": line + 1,
                              "item_id": item_id, "item_category": ITEM_CATEGORIES[category],
                              "item_price_usd": line_cents / 100})
        details = {
            "restaurant_id": restaurant_id,
            "courier_id": np.where(done, np.char.add(np.char.add(zone, "-C"), number(courier)), None),
            "fulfillment_type": np.full(n, "delivery"),  # the plan counts food delivery orders only
            "item_count": count,
            "payment_method": rng.choice(PAYMENT_METHODS[0], n, p=PAYMENT_METHODS[1]),
            "device_category": rng.choice(DEVICE_CATEGORIES[0], n, p=DEVICE_CATEGORIES[1]),
            "delivery_fee_usd": np.where(done & ~free, fee, 0.0),
            "tip_usd": tip, **stages}
        last = log.pop("record_available_time")
        return log.assign(**details, record_available_time=last), items

    def _context(self, dates: pd.DatetimeIndex, zone: np.ndarray) -> dict[str, np.ndarray]:
        """Market and calendar context for each order's local date and zone. It does not change any outcome.

        Draws are seeded by the plan seed and the date, so every cohort sees the same day in the same city.
        """
        holidays = set(USFederalHolidayCalendar().holidays(dates.min(), dates.max()))
        zone_index = np.searchsorted(ZONES, zone)
        columns = {name: np.zeros(len(dates), dtype) for name, dtype in (
            ("is_holiday", bool), ("major_local_event", bool), ("severe_weather", bool),
            ("concurrent_promotion", bool), ("restaurant_availability", float), ("delivery_capacity", float))}
        codes, unique = pd.factorize(dates)
        for i, day in enumerate(unique):
            rng = np.random.default_rng([self.spec.seed, day.toordinal(), 7])
            city = rng.random(3)
            zones = {"major_local_event": rng.random(len(ZONES)) < 0.03,
                     "restaurant_availability": rng.beta(30, 4, len(ZONES)).round(3),
                     "delivery_capacity": np.clip(rng.normal(1, 0.08, len(ZONES)), 0.7, 1.3).round(3)}
            mask = codes == i
            columns["is_holiday"][mask] = day in holidays
            columns["severe_weather"][mask] = city[0] < 0.05
            columns["concurrent_promotion"][mask] = city[1] < 0.10
            for name, values in zones.items():
                columns[name][mask] = values[zone_index[mask]]
        return columns
