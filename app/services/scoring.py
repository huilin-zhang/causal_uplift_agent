"""Current subscribers joined with their uplift scores, for /policy/recommend.

Moved here from the archived campaign agent graph
(archive/agents_archive/causal_targeting_agent.py).
"""

from __future__ import annotations

import pandas as pd

from app.services.deps import Deps


def load_scores(deps: Deps) -> pd.DataFrame:
    """Use the stored batch scores when they match the champion; otherwise score now."""
    current = deps.store.read_table("current_subscribers")
    if "scores" in deps.store.tables():
        scores = deps.store.read_table("scores")
        if deps.scorer is None or (
            "model_version" in scores and scores["model_version"].eq(deps.scorer.version).all()
        ):
            return current.merge(scores, on="customer_id", validate="one_to_one")
    if deps.scorer is None:
        raise RuntimeError("no usable scores and no model; run the pipeline first")
    return deps.scorer.score(current)
