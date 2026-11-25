"""Estimate · distribution of the estimated effects."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.agents.contracts import RoundSpec
from app.agents.estimate_segments import engagement


def effect_distribution(models, test: pd.DataFrame, spec: RoundSpec, truth: np.ndarray | None) -> dict:
    _, effects = models.predict(test)
    edges = np.linspace(-0.05, 0.15, 41)
    result = {}
    for arm in range(1, len(spec.actions)):
        values = effects[:, arm]
        item = {"p10": float(np.quantile(values, 0.1)), "median": float(np.median(values)),
                "p90": float(np.quantile(values, 0.9)), "mean": float(values.mean()),
                "share_negative": float((values < 0).mean()),
                "histogram": np.histogram(np.clip(values, edges[0], edges[-1] - 1e-9), edges)[0].tolist()}
        if truth is not None:
            item["true_mean"] = float((truth[:, arm] - truth[:, 0]).mean())
        interval = models.forest_interval(test, arm)
        if interval is not None:
            low, high = interval
            item["forest_interval_width"] = float(np.median(high - low))
            item["forest_share_excluding_zero"] = float(((low > 0) | (high < 0)).mean())
        result[str(arm)] = item
    by_segment = []
    for name, labels in (("Lifecycle", test["lifecycle"]), ("Engagement", engagement(test))):
        for value in sorted(labels.unique()):
            rows = (labels == value).to_numpy()
            by_segment.append({"family": name, "segment": str(value), "users": int(rows.sum()),
                               **{str(arm): float(effects[rows, arm].mean()) for arm in range(1, len(spec.actions))}})
    return {"model": models.selected, "edges": edges.tolist(), "arms": result, "by_segment": by_segment}
