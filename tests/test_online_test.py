"""Online policy test: triggered CUPED estimator, cost ratio and power planning."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.agents.online_test import adjusted_difference, plan_power, ratio_interval


def _policy_frame(n: int = 40_000, effect: float = 0.04, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 2, n)
    covariate = rng.poisson(2, n)
    base = 0.15 + 0.03 * covariate
    triggered = rng.random(n) < 0.3
    # Only triggered users receive different actions, so only they carry the policy effect.
    y = (rng.random(n) < base + effect * (triggered & (group == 1))).astype(float)
    return pd.DataFrame({"group": group, "x": covariate, "outcome": y, "triggered": triggered})


def test_triggered_cuped_estimate_recovers_the_all_user_effect():
    frame = _policy_frame()
    share = frame["triggered"].mean()
    triggered = frame[frame["triggered"]]
    primary = adjusted_difference(triggered, "outcome", "x", share)
    plain = adjusted_difference(frame, "outcome", None)
    true_all_user = 0.04 * share
    assert primary["lower"] < true_all_user < primary["upper"]
    assert plain["lower"] < true_all_user < plain["upper"]
    # Same estimand, smaller standard error: dropping users with identical actions and adjusting for X.
    assert primary["se"] < 0.8 * plain["se"]
    assert primary["cuped_theta"] > 0


def test_adjusted_difference_needs_mature_outcomes():
    frame = _policy_frame(n=200)
    frame.loc[0, "outcome"] = np.nan
    assert adjusted_difference(frame, "outcome", "x") is None


def test_ratio_interval_matches_the_ratio_of_differences():
    rng = np.random.default_rng(1)
    n = 20_000
    group = np.repeat([0, 1], n)
    outcome = rng.random(2 * n) < np.where(group == 1, 0.30, 0.25)
    cost = rng.exponential(np.where(group == 1, 0.10, 0.05))
    frame = pd.DataFrame({"group": group, "outcome": outcome.astype(float), "cost": cost})
    result = ratio_interval(frame, "cost", "outcome")
    by_arm = frame.groupby("group").mean()
    expected = (by_arm.loc[1, "cost"] - by_arm.loc[0, "cost"]) / (by_arm.loc[1, "outcome"] - by_arm.loc[0, "outcome"])
    assert result["estimate"] == pytest.approx(expected)
    assert result["lower"] < expected < result["upper"]
    assert result["method"] == "Fieller"


def test_fieller_interval_is_unbounded_when_the_denominator_is_noise():
    rng = np.random.default_rng(3)
    n = 500
    frame = pd.DataFrame({"group": np.repeat([0, 1], n), "outcome": (rng.random(2 * n) < 0.25).astype(float),
                          "cost": rng.exponential(0.05, 2 * n) + np.repeat([0.0, 0.05], n)})
    result = ratio_interval(frame, "cost", "outcome")
    assert result["lower"] is None and result["upper"] is None


class _Online:
    minimum_lift = 0.003
    power = 0.8
    holdout_share = 0.05
    exploration_share = 0.10


class _Spec:
    cuped = "x"
    online = _Online()


def test_plan_power_reaches_the_target_at_the_required_size():
    rng = np.random.default_rng(2)
    x = rng.poisson(2, 10_000)
    reference = pd.DataFrame({"x": x, "outcome": (rng.random(10_000) < 0.15 + 0.04 * x).astype(float)})
    rough = plan_power(reference, _Spec(), 10_000, 0.36)
    exact = plan_power(reference, _Spec(), rough["required_per_arm"], 0.36)
    assert exact["approximate_power"] == pytest.approx(0.8, abs=0.005)
    assert rough["required_users"] == int(np.ceil(rough["required_per_arm"] / 0.425))
    # Triggering and CUPED need fewer users than the plain comparison.
    assert rough["required_per_arm"] < rough["plain_required_per_arm"]
    # With a triggered mask, the variance and R² come from the triggered reference users only.
    mask = x >= 3
    narrowed = plan_power(reference, _Spec(), 10_000, 0.36, mask)
    assert narrowed["reference_rows"] == int(mask.sum())
    assert narrowed["triggered_variance"] == pytest.approx(reference.loc[mask, "outcome"].var())
