"""Shared fixtures: simulated data and small toy datasets."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.config import get_settings
from app.data.simulate import feature_matrix, simulate

# Tests stay offline: no Gemini embedding call per search. The vector tests pass their own retriever.
os.environ.setdefault("UPLIFT_RAG_VECTOR", "0")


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


def toy_rct(n: int = 4000, seed: int = 0):
    """Tiny dataset with a strong, known effect: x0 > 0 halves churn; x0 <= 0 has no effect."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"x0": rng.normal(size=n), "x1": rng.normal(size=n)})
    t = rng.binomial(1, 0.5, size=n)
    base = 0.4
    tau = np.where(x["x0"] > 0, 0.2, 0.0)
    y = rng.binomial(1, np.where(t == 1, base - tau, base))
    return x, t, y, tau
