"""Shared fixtures. `empty_artifacts` points the settings at an empty temporary
artifacts folder, so the API tests start with no trained model."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.config import get_settings, reset_settings
from app.data.simulate import feature_matrix, simulate


def pytest_collection_modifyitems(config, items):
    """Skip `knowledge` tests when the knowledge cards are absent.

    docs/ is kept local and is not in the public repo, so a fresh clone (and CI) has no cards to search.
    """
    if Path(get_settings()["paths"]["knowledge"][0]).is_dir():
        return
    skip = pytest.mark.skip(reason="docs/tech knowledge is local-only and not in this checkout")
    for item in items:
        if "knowledge" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def sim_cfg(settings):
    return settings["sim"]


@pytest.fixture(scope="session")
def rct(sim_cfg) -> pd.DataFrame:
    return simulate(20_000, 1, sim_cfg)


@pytest.fixture(scope="session")
def rct_x(rct) -> pd.DataFrame:
    return feature_matrix(rct)


@pytest.fixture(scope="session")
def empty_artifacts(tmp_path_factory):
    """Settings that point at an empty artifacts folder, so the API starts with no trained model."""
    folder = tmp_path_factory.mktemp("artifacts")
    env = {"UPLIFT_ARTIFACTS": str(folder), "AGENT_PROVIDER": "deterministic", "MLFLOW_DISABLE_AGENT_HINT": "1"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    reset_settings()
    yield get_settings()
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    reset_settings()


def toy_rct(n: int = 4000, seed: int = 0):
    """Tiny dataset with a strong, known effect: x0 > 0 halves churn; x0 <= 0 has no effect."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"x0": rng.normal(size=n), "x1": rng.normal(size=n)})
    t = rng.binomial(1, 0.5, size=n)
    base = 0.4
    tau = np.where(x["x0"] > 0, 0.2, 0.0)
    y = rng.binomial(1, np.where(t == 1, base - tau, base))
    return x, t, y, tau
