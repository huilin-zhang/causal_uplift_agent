"""Stage 5 building blocks on small arrays: tie handling, calibration error, BLP, list overlap and seed summaries."""

import numpy as np
import pytest

from app.agents.evaluate_scorecard import BINS, blp_fit, calibration_bins, calibration_summary, top_list
from app.agents.evaluate_seeds import _summary, overlap, weighted_overlap
from app.causal.metrics import tie_key


def _noisy(effect: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """An effect as the models store it: clip(baseline + effect) - baseline, with floating-point noise."""
    return np.clip(baseline + effect, 0, 1) - baseline


def test_float_noise_does_not_break_ties():
    rng = np.random.default_rng(1)
    baseline = rng.uniform(0.05, 0.6, 1_000)
    constant = _noisy(np.full(1_000, 0.013), baseline)
    assert len(np.unique(constant)) > 1 and len(np.unique(tie_key(constant))) == 1
    # One tie group stays in one bin, whatever the baselines: a constant prediction is a single bin.
    bins = calibration_bins(constant)
    assert len(bins) == 1 and sorted(bins[0]) == list(range(1_000))
    # Ties at the cut are broken by the user ID, not by the noise.
    stable = np.arange(1_000)[::-1]
    assert top_list(constant, stable, np.arange(1_000), 3).tolist() == [999, 998, 997]


def test_bins_without_ties_are_the_equal_split_and_tie_groups_stay_whole():
    effect = np.random.default_rng(2).normal(size=103)
    bins = calibration_bins(effect)
    expected = np.array_split(np.argsort(effect, kind="stable"), BINS)
    assert [b.tolist() for b in bins] == [e.tolist() for e in expected]
    # Seven leaf values (an uplift tree): no value is split across bins.
    leaves = np.repeat(np.arange(7) / 100, [30, 5, 40, 2, 10, 8, 5])
    groups = calibration_bins(leaves)
    assert sum(len(g) for g in groups) == 100 and len(groups) <= BINS
    for value in np.unique(leaves):
        assert sum(np.isin(np.flatnonzero(leaves == value), g).any() for g in groups) == 1


def test_calibration_summary_gives_the_error_its_noise_floor_and_test():
    bins = [{"predicted_effect": 0.01, "estimated_effect": 0.03, "se": 0.02},
            {"predicted_effect": 0.02, "estimated_effect": 0.01, "se": 0.01}]
    summary = calibration_summary(bins)
    assert summary["estimate"] == pytest.approx(0.015)
    assert summary["noise_floor"] == pytest.approx(0.015 * np.sqrt(2 / np.pi))
    assert summary["chi_square"] == pytest.approx(1 + 1) and summary["df"] == 2 == summary["bins"]
    assert 0 < summary["p"] < 1


def test_blp_recovers_a_known_slope_and_skips_constant_scores():
    rng = np.random.default_rng(0)
    score = rng.normal(size=4_000)
    target = 0.2 + 1.5 * score + rng.normal(size=4_000)
    fit = blp_fit(score, target)
    assert fit["lower"] < 1.5 < fit["upper"] and fit["slope"] == pytest.approx(1.5, abs=0.1)
    assert fit["upper"] - fit["slope"] == pytest.approx(1.96 * fit["slope_se"])
    assert blp_fit(np.full(100, 0.3), target[:100]) is None


def test_overlap_of_selected_lists():
    lists = [np.array([1, 2, 3, 4]), np.array([1, 2, 3, 5]), np.array([1, 2, 6, 7])]
    stats = overlap(lists)
    assert stats["matrix"][0] == [1.0, 0.75, 0.5] and stats["matrix"][1][2] == 0.5
    assert stats["mean_pair"] == pytest.approx((0.75 + 0.5 + 0.5) / 3) and stats["min_pair"] == 0.5
    assert stats["in_all"] == 2 and stats["in_any"] == 7 and stats["sizes"] == [4, 4, 4]
    # Lists of different sizes: shared users over the larger list.
    assert overlap([np.array([1, 2]), np.array([1, 2, 3, 4])])["matrix"][0][1] == 0.5


def test_weighted_overlap_shares_tied_users():
    # Top 2 of 4 users. Run A: users 0 and 1. Run B: user 0, then users 1 and 2 tied for the last place.
    a = np.array([1.0, 1.0, 0.0, 0.0])
    b = np.array([1.0, 0.5, 0.5, 0.0])
    stats = weighted_overlap([a, b], 2)
    assert stats["matrix"][0][1] == pytest.approx((1 + 0.5) / 2)
    assert stats["in_all"] == pytest.approx(1.5) and stats["in_any"] == pytest.approx(2.5)


def test_seed_summary():
    assert _summary([1.0, 3.0]) == {"mean": 2.0, "sd": pytest.approx(np.sqrt(2)), "min": 1.0, "max": 3.0}
    assert _summary([None, 1.0]) is None and _summary([2.0])["sd"] is None
