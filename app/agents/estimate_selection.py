"""Estimate · use the servable model with the lowest validation loss on doubly robust targets (test data unused)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.agents.estimate_models import COMPLEXITY, FittedModels


def dr_effects(frame: pd.DataFrame, mu: np.ndarray) -> np.ndarray:
    rows = np.arange(len(frame))
    arm = frame["action"].to_numpy(int)
    pseudo = mu.copy()
    pseudo[rows, arm] += (frame["outcome"].to_numpy() - mu[rows, arm]) / frame["propensity"].to_numpy()
    return pseudo - pseudo[:, :1]


def validation_losses(predictions: dict[str, np.ndarray], pseudo: np.ndarray) -> dict:
    """Mean squared distance to the DR targets, and each model's paired difference from the best."""
    squared = {name: ((effects - pseudo) ** 2).mean(axis=1) for name, effects in predictions.items()}
    losses = {name: float(values.mean()) for name, values in squared.items()}
    best = min(losses, key=losses.get)
    paired = {}
    for name, values in squared.items():
        diff = values - squared[best]
        paired[name] = {"difference": float(diff.mean()),
                        "se": float(diff.std(ddof=1) / np.sqrt(len(diff))) if name != best else 0.0}
    return {"losses": losses, "best": best, "paired": paired}


def select_model(models: FittedModels, validation: pd.DataFrame, extra: dict[str, np.ndarray] | None = None) -> dict:
    """Pick the servable model with the lowest validation DR loss. The test split is never read here."""
    # Freeze the nuisance surface and use the same validation DR targets for all candidates.
    nuisance, _ = models.predict(validation, "t_learner")
    pseudo = dr_effects(validation, nuisance)[:, 1:]
    predictions = {name: models.predict(validation, name)[1][:, 1:] for name in models.available}
    servable = validation_losses(predictions, pseudo)
    models.selected = servable["best"]
    every = validation_losses({**predictions, **(extra or {})}, pseudo)
    within = [name for name in COMPLEXITY + tuple(extra or ())
              if name in every["paired"]
              and every["paired"][name]["difference"] <= every["paired"][name]["se"] + 1e-12]
    return {"selected": models.selected, "validation_dr_loss": every["losses"],
            "paired_vs_best": every["paired"], "best_overall": every["best"], "within_one_se": within,
            "servable": list(models.available), "validation_rows": len(validation),
            "selection_rule": "Lowest validation DR loss across non-control actions among servable models"}
