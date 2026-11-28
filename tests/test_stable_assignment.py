"""Hash bucketing: a user's arm depends only on (salt, user_id, shares)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.agents.treatment_assignment import allocation, randomize, stable_uniform

SHARES = {-1: 0.1, 0: 0.45, 1: 0.45}
CUT = pd.Timestamp("2026-01-01")


def _frame(ids) -> pd.DataFrame:
    return pd.DataFrame({"user_id": list(ids), "stratum": "a"})


def _arms(frame, salt=7) -> pd.Series:
    return randomize(frame, SHARES, salt, CUT).set_index("user_id")["group"]


def test_same_user_same_arm_across_batches_and_row_order():
    full = _arms(_frame(range(20_000)))
    shuffled = _arms(_frame(np.random.default_rng(0).permutation(20_000)))
    subset = _arms(_frame(range(5_000, 9_000)))
    later_batch = _arms(_frame(range(10_000, 30_000)))  # overlaps the first batch
    assert (full.loc[shuffled.index] == shuffled).all()
    assert (full.loc[subset.index] == subset).all()
    overlap = later_batch.index.intersection(full.index)
    assert (full.loc[overlap] == later_batch.loc[overlap]).all()


def test_repeated_calls_are_identical():
    assert _arms(_frame(range(1000))).equals(_arms(_frame(range(1000))))


def test_different_salt_reshuffles():
    a, b = _arms(_frame(range(5000)), 1), _arms(_frame(range(5000)), 2)
    assert (a != b).mean() > 0.3


def test_shares_are_respected_and_pass_srm():
    rows = randomize(_frame(range(50_000)), SHARES, 3, CUT)
    freq = rows["group"].value_counts(normalize=True)
    for arm, share in SHARES.items():
        assert abs(freq[arm] - share) < 0.01
    assert allocation(rows, SHARES)["srm_p"] > 0.001


def test_stable_uniform_is_in_unit_interval_and_independent_of_batch():
    u = stable_uniform(np.arange(1000), 5)
    assert ((u >= 0) & (u < 1)).all()
    assert np.array_equal(u[10:20], stable_uniform(np.arange(10, 20), 5))


def test_old_saved_tables_load_with_time_names(tmp_path):
    from app.agents.record import read_frame
    old = pd.DataFrame({"user_id": [1], "assigned_at": [CUT], "primary_available_at": [CUT], "x": [1]})
    old.to_parquet(tmp_path / "t.parquet")
    assert {"assigned_time", "primary_available_time", "x"} <= set(read_frame(tmp_path / "t.parquet").columns)
