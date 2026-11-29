"""Estimate · pick the uplift model with the lowest validation loss on doubly robust targets (test data unused).

`uplift_models` builds the per-candidate record once (settings, validation loss, gap to best, spread of the
predicted effects). round.json holds it, the stage 4 report reads it, and MLflow logs the same values, so the
three cannot disagree. round.json is the master copy: MLflow also stores round.json itself as an artifact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.agents.estimate_models import FOREST, FittedModels, UpliftTree

# The uplift candidates, in the order the report lists them. Constant effect, k-means and the X-Learner are still
# fitted for the stage 5 scorecard, but they are not candidates (the four arms are balanced, so the X-Learner's
# gain over the S- and T-Learner is small).
CANDIDATES = ("s_learner", "t_learner", "uplift_tree", "causal_forest")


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


def _predictions(models: FittedModels, validation: pd.DataFrame) -> dict[str, np.ndarray]:
    return {name: models.predict(validation, name)[1][:, 1:] for name in CANDIDATES if name in models.available}


def select_model(models: FittedModels, validation: pd.DataFrame) -> dict:
    """Pick the candidate with the lowest validation DR loss. The test split is never read here.

    The DR targets are unbiased for every candidate because the arm shares are known: a poor T-Learner nuisance
    adds noise to the targets but does not favour the T-Learner.
    """
    known = validation.groupby("action")["propensity"].nunique()
    if not known.eq(1).all():
        raise ValueError("DR targets need the known arm shares: the propensity differs within an arm.")
    # Freeze the nuisance surface and use the same validation DR targets for all candidates.
    nuisance, _ = models.predict(validation, "t_learner")
    pseudo = dr_effects(validation, nuisance)[:, 1:]
    every = validation_losses(_predictions(models, validation), pseudo)
    models.selected = every["best"]
    within = [name for name in every["paired"]
              if every["paired"][name]["difference"] <= every["paired"][name]["se"] + 1e-12]
    return {"selected": models.selected, "validation_dr_loss": every["losses"],
            "paired_vs_best": every["paired"], "best_overall": every["best"], "within_one_se": within,
            "servable": list(every["losses"]), "validation_rows": len(validation),
            "selection_rule": "Lowest validation DR loss across non-control actions among the uplift candidates"}


def _spread(effects: np.ndarray) -> dict:
    return {"mean": float(effects.mean()), "p10": float(np.quantile(effects, 0.1)),
            "median": float(np.median(effects)), "p90": float(np.quantile(effects, 0.9)),
            "share_below_zero": float((effects < 0).mean())}


def _settings(models: FittedModels, actions: list[str], probability: float) -> dict[str, dict]:
    """The settings of each candidate, read from the fitted models."""
    n = len(models.features)
    short = [name.removesuffix(" coupon") for name in actions]
    t = models.arm_models[0].m0.get_params()
    s = models.s_model.get_params()
    tree = models.trees[0].tree
    lgbm = lambda p: {"trees_learning_rate_leaves": f"{p['n_estimators']}, {p['learning_rate']}, {p['num_leaves']}",  # noqa: E731
                      "min_users_per_leaf": str(p["min_child_samples"]),
                      "row_and_feature_sampling": f"{p['subsample']:.0%}, {p['colsample_bytree']:.0%}"}
    out = {
        "s_learner": {"model": "One LightGBM classifier",
                      "inputs": f"{n} user features + coupon arm ("
                                + ", ".join(f"{i} = {'none' if i == 0 else name}" for i, name in enumerate(short)) + ")",
                      **lgbm(s)},
        "t_learner": {"model": "LightGBM classifier, two per coupon: one on its no-coupon users, one on its coupon users",
                      "inputs": f"{n} user features",
                      "pairs": ", ".join(f"{name} vs none" for name in short[1:])
                               + f" ({2 * (len(actions) - 1)} models)",
                      **lgbm(t)},
        "uplift_tree": {"model": "scikit-learn regression tree on the transformed outcome Z = Y (T − e) / (e (1 − e)), "
                                 "one tree per coupon against no coupon",
                        "inputs": f"{n} user features", "max_depth": str(tree.max_depth),
                        "min_users_per_leaf": str(tree.min_samples_leaf),
                        "honest_estimates": "Tree grown on a random half of train; leaf effects re-estimated on the "
                                            "other half",
                        "small_leaves": f"A leaf with fewer than {UpliftTree.MIN_ARM} users in either arm gets the "
                                        "overall difference"},
    }
    if models.forest is not None:
        forest = models.forest
        out["causal_forest"] = {
            "model": f"econml CausalForestDML, all {len(actions)} arms in one model", "inputs": f"{n} user features",
            "trees": str(forest.n_estimators), "min_users_per_leaf": str(forest.min_samples_leaf),
            "share_of_train_rows_per_tree": f"{forest.max_samples:.0%}",
            "honest_splits": "Yes (one half of each sample picks the splits, the other half estimates the effects)"
                             if forest.honest else "No",
            "outcome_model": f"LightGBM regressor, {FOREST['outcome_trees']} trees, other settings as above",
            "treatment_model": f"Known arm shares ({probability:.0%} each)", "cross_fitting_folds": str(forest.cv)}
    return out


def uplift_models(models: FittedModels, validation: pd.DataFrame, selection: dict, actions: list[str],
                  probability: float, seed: int, train_rows: int) -> dict:
    """The record of every uplift candidate on validation users. round.json stores it; MLflow logs the same values."""
    predictions = _predictions(models, validation)
    settings = _settings(models, actions, probability)
    paired, within = selection["paired_vs_best"], set(selection["within_one_se"])
    order = sorted(predictions, key=lambda name: selection["validation_dr_loss"][name])
    shared = models.s_model.get_params()
    return {
        "validation_users": len(validation), "train_users": train_rows, "selected": selection["selected"],
        "shared_settings": {"trees": shared["n_estimators"], "learning_rate": shared["learning_rate"],
                            "leaves": shared["num_leaves"], "min_users_per_leaf": shared["min_child_samples"],
                            "row_sampling": shared["subsample"], "feature_sampling": shared["colsample_bytree"],
                            "seed": seed},
        "candidates": [{"model": name, "settings": settings[name],
                        "validation": {"dr_loss": selection["validation_dr_loss"][name],
                                       "gap_to_best": paired[name]["difference"], "gap_se": paired[name]["se"],
                                       "within_one_se": name in within},
                        "effects": {str(arm + 1): _spread(predictions[name][:, arm])
                                    for arm in range(predictions[name].shape[1])}}
                       for name in order],
    }
