"""Synthetic restaurant users and coupon delivery for the registered experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from app.agents.contracts import RoundSpec, SimulatedTrueEffect, Trial

RATES = np.array([0, 5, 15, 25])


def threshold(spend: np.ndarray, orders: np.ndarray) -> np.ndarray:
    return np.where(orders > 0, np.maximum(15, np.ceil(spend / 5) * 5), 25).astype(int)


def discounts(thresholds: np.ndarray, rates: np.ndarray = RATES) -> np.ndarray:
    # Discount is threshold × rate, rounded half-up to $0.50, with a $1 minimum.
    half_dollars = (thresholds[:, None].astype(int) * rates + 25) // 50
    return np.where(rates == 0, 0, np.maximum(1, half_dollars / 2))


class CouponSimulator:
    def __init__(self, spec: RoundSpec):
        self.spec = spec
        self.effects = spec.simulated_true_effect or SimulatedTrueEffect()

    def snapshot(self, stage: str, n: int, seed: int, cutoff: pd.Timestamp,
                 previous: pd.DataFrame | None = None) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        code = {"first": 1, "online": 2, "refresh": 3, "week": 4}[stage]
        lifecycle = rng.choice(["new", "lapsed", "active"], n, p=[0.25, 0.25, 0.50])
        new, lapsed = lifecycle == "new", lifecycle == "lapsed"
        orders = np.where(new, 0, rng.poisson(np.where(lapsed, 1.4, 6.0)))
        previous_28 = rng.binomial(orders, np.where(lapsed, 0, 0.45))
        previous_7 = rng.binomial(previous_28, 0.26)
        subtotal = np.clip(rng.normal(28, 9, n), 9, 55).round(2)
        mean = np.where(orders > 0, subtotal, 0)
        limits = threshold(mean, orders)
        recency = np.select([previous_7 > 0, previous_28 > 0, orders > 0],
                            [rng.integers(1, 8, n), rng.integers(8, 29, n), rng.integers(29, 91, n)], default=91)
        active_days = rng.binomial(7, np.where(new, 0.44, np.where(lapsed, 0.22, 0.58)))
        df = pd.DataFrame({
            "user_id": (cutoff.toordinal() * 10 + code) * 1_000_000 + np.arange(n),
            "account_days": np.where(new, rng.integers(1, 30, n), rng.integers(30, 1500, n)),
            "lifetime_orders": orders + rng.poisson(np.where(new, 0, np.where(lapsed, 2, 8))),
            "order_recency_days": recency, "orders_7d": previous_7, "orders_28d": previous_28,
            "orders_90d": orders, "subtotal_mean_90d": mean,
            "subtotal_median_90d": np.where(orders, np.maximum(0, subtotal + rng.normal(0, 2, n)), 0),
            "threshold_hit_share": np.round(np.where(orders, rng.beta(3, 5, n), 0), 3),
            "active_days_7d": active_days,
            "coupon_order_share_28d": np.where(previous_28 > 0, rng.beta(2, 5, n), 0),
            "member": rng.binomial(1, np.where(new, 0.06, 0.22)),
            "threshold_usd": limits, "lifecycle": lifecycle,
            "history_group": np.select([orders == 0, orders <= 2], ["0", "1–2"], default="3+"),
            "threshold_band": np.minimum(limits, 40),
            "prior_delivery_count": np.zeros(n, dtype=int),
            "days_since_delivery": np.full(n, 365),
        })
        if stage == "refresh" and previous is not None:
            carried = previous.sample(n=int(0.9 * n), random_state=seed).copy()
            # Simulate new activity between cutoffs and retain known exposure history.
            carried["active_days_7d"] = np.clip(carried["active_days_7d"] + rng.integers(-1, 2, len(carried)), 0, 7)
            delivered = carried["delivered"].eq(True) & carried["delivered_at"].le(cutoff)
            carried["prior_delivery_count"] += delivered.astype(int)
            carried.loc[delivered, "days_since_delivery"] = (cutoff - carried.loc[delivered, "delivered_at"]).dt.days
            df = pd.concat([carried[df.columns], df.iloc[:n - len(carried)]], ignore_index=True)
        # Collapse only the low-volume new-user combinations by construction (new users start at $25).
        df["stratum"] = df["threshold_band"].astype(str) + ":" + df["lifecycle"]
        df["feature_at"] = cutoff - pd.Timedelta(hours=2)
        df["available_at"] = cutoff - pd.Timedelta(hours=1)
        return df

    def screening(self, n: int, seed: int) -> dict[str, int]:
        """Simulated upstream exclusions before the eligible snapshot. Counts only; excluded users are not modeled."""
        rng = np.random.default_rng(seed)
        return {"Opted out of promotional offers": int(rng.binomial(n, 0.031)),
                "Account under fraud or payment review": int(rng.binomial(n, 0.004)),
                "Outside supported delivery regions": int(rng.binomial(n, 0.012)),
                "Active in another coupon experiment": int(rng.binomial(n, 0.018))}

    def limits(self, snapshot: pd.DataFrame) -> np.ndarray:
        if not snapshot["threshold_usd"].isin(np.arange(15, 61, 5)).all():
            raise ValueError("Coupon thresholds must be $5 multiples between $15 and $60.")
        return discounts(snapshot["threshold_usd"].to_numpy())

    def _probabilities(self, snapshot: pd.DataFrame) -> np.ndarray:
        signal = (-1.8 + 0.41 * snapshot["active_days_7d"] + 0.26 * np.log1p(snapshot["orders_28d"])
                  - 0.44 * snapshot["lifecycle"].eq("lapsed") - 0.65 * snapshot["lifecycle"].eq("new")
                  + 0.35 * snapshot["member"])
        base = expit(signal.to_numpy())
        # Susceptibility and natural ordering have different drivers.
        responsive = (snapshot["active_days_7d"].between(2, 4).to_numpy() &
                      (snapshot["coupon_order_share_28d"].to_numpy() > 0.20))
        low_engagement = snapshot["active_days_7d"].le(1).to_numpy()
        stretch = (snapshot["threshold_usd"].to_numpy() >= 35)
        effects = self.effects
        response = (effects.base_lift + effects.responsive_lift * responsive
                    - effects.low_engagement_penalty * low_engagement - effects.high_threshold_penalty * stretch)
        curves = np.column_stack([
            np.zeros(len(base)), effects.coupon_5_multiplier * response, response,
            effects.coupon_25_multiplier * response - effects.coupon_25_high_threshold_penalty * stretch,
        ])
        return np.clip(base[:, None] + curves, 0.001, 0.999)

    def truth(self, snapshot: pd.DataFrame) -> np.ndarray:
        delivered = self._probabilities(snapshot)
        return delivered[:, :1] + self.effects.delivery_probability * (delivered - delivered[:, :1])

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
        orders = orderer * (1 + rng.poisson(0.16, n))
        redeemed = claimed & orderer & (rng.random(n) < (0.35 + 0.4 * rows["threshold_hit_share"].to_numpy()))
        cost = self.limits(rows)[np.arange(n), actions] * redeemed
        long_orders = orders + rng.poisson(0.35 + 2.6 * probabilities[:, 0])
        assignments = assignments.copy()
        deliveries = assignments[["user_id"]].assign(
            delivered=delivered, delivered_at=(assignments["assigned_at"] + pd.Timedelta(minutes=1)).where(delivered),
            actual_action=actual, shown=shown, claimed=claimed, redeemed=redeemed, cost=cost)
        windows = self.spec
        outcomes = assignments[["user_id"]].assign(
            outcome=orderer.astype(int), orders=orders, long_outcome=long_orders,
            gross_value=orders * 13.5,
            checkout_error=rng.random(n) < 0.008,
            cancel_or_refund=rng.random(n) < 0.01,
            primary_available_at=assignments["assigned_at"] + pd.Timedelta(
                hours=windows.primary_hours + windows.label_lag_hours),
            long_available_at=assignments["assigned_at"] + pd.Timedelta(
                hours=windows.long_hours + windows.label_lag_hours))
        return Trial(assignments, deliveries, outcomes)
