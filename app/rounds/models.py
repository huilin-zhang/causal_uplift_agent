"""Multi-action outcome/effect models using the existing binary uplift learners."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app.causal.learners import KMeansUplift, Propensity, TLearner, XLearner, _reg
from app.rounds.contracts import RoundSpec

MODEL_NAMES = ("constant", "cluster", "t_learner", "x_learner")
TREE = {"n_jobs": 2, "n_estimators": 120, "min_child_samples": 100}


@dataclass
class FittedModels:
    features: tuple[str, ...]
    arm_models: list[TLearner]
    cluster_models: list[KMeansUplift]
    x_models: list[XLearner]
    gross_models: list
    cost_models: list
    means: np.ndarray
    selected: str = "constant"

    def predict(self, frame: pd.DataFrame, name: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        x = frame[list(self.features)]
        baseline = self.arm_models[0].m0.predict_proba(x)[:, 1]
        name = name or self.selected
        if name == "constant":
            effects = np.broadcast_to(self.means, (len(x), len(self.means)))
        elif name == "cluster":
            effects = np.column_stack([-model.predict(x) for model in self.cluster_models])
        elif name == "t_learner":
            effects = np.column_stack([-model.predict(x) for model in self.arm_models])
        else:
            effects = np.column_stack([-model.predict(x) for model in self.x_models])
        mu = np.column_stack([baseline, np.clip(baseline[:, None] + effects, 0, 1)])
        return mu, mu - baseline[:, None]

    def economics(self, frame: pd.DataFrame, limits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = frame[list(self.features)]
        gross = np.column_stack([model.predict(x) for model in self.gross_models])
        cost = np.column_stack([np.zeros(len(x))] + [model.predict(x) for model in self.cost_models])
        return gross - gross[:, :1], np.clip(cost, 0, limits), self.predict(frame)[1]


def split(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, ...]:
    train, rest = train_test_split(frame, test_size=0.4, random_state=seed, stratify=frame["group"])
    validation, test = train_test_split(rest, test_size=0.5, random_state=seed + 1, stratify=rest["group"])
    return tuple(part.sort_values("user_id").reset_index(drop=True) for part in (train, validation, test))


def fit_models(train: pd.DataFrame, spec: RoundSpec) -> FittedModels:
    x = train[list(spec.features)]
    treatment = train["group"].to_numpy()
    y = train["outcome"].to_numpy()
    for arm in range(len(spec.actions)):
        if len(np.unique(y[treatment == arm])) != 2:
            raise ValueError(f"Training arm {arm} requires both outcomes.")
    arm_models = []
    cluster_models = []
    x_models = []
    gross_models = []
    cost_models = []
    means = []
    for arm, action in enumerate(spec.actions):
        mask = treatment == arm
        gross_models.append(_reg(spec.seed + arm, TREE).fit(x[mask], train.loc[mask, "gross_value"]))
        if arm == 0:
            continue
        cost_models.append(_reg(spec.seed + arm, TREE).fit(x[mask], train.loc[mask, "cost"]))
        pairs = mask | (treatment == 0)
        pair_t = treatment[pairs] == arm
        # The repository binary learners return a reduction. The wrapper returns an increase.
        propensity = Propensity(known=action.probability / (action.probability + spec.actions[0].probability))
        arm_models.append(TLearner(spec.seed, TREE).fit(x[pairs], pair_t, y[pairs]))
        cluster_models.append(KMeansUplift(k=6, seed=spec.seed).fit(x[pairs], pair_t, y[pairs]))
        x_models.append(XLearner(spec.seed, propensity, TREE).fit(x[pairs], pair_t, y[pairs]))
        means.append(y[mask].mean() - y[treatment == 0].mean())
    return FittedModels(spec.features, arm_models, cluster_models, x_models, gross_models, cost_models,
                        np.array(means))


def dr_effects(frame: pd.DataFrame, mu: np.ndarray) -> np.ndarray:
    rows = np.arange(len(frame))
    arm = frame["action"].to_numpy(int)
    pseudo = mu.copy()
    pseudo[rows, arm] += (frame["outcome"].to_numpy() - mu[rows, arm]) / frame["propensity"].to_numpy()
    return pseudo - pseudo[:, :1]


def select_model(models: FittedModels, validation: pd.DataFrame) -> dict:
    # Freeze the nuisance surface and use the same validation DR targets for all candidates.
    nuisance, _ = models.predict(validation, "t_learner")
    pseudo = dr_effects(validation, nuisance)[:, 1:]
    losses = {name: float(np.mean((models.predict(validation, name)[1][:, 1:] - pseudo) ** 2))
              for name in MODEL_NAMES}
    models.selected = min(losses, key=losses.get)
    return {"selected": models.selected, "validation_dr_loss": losses,
            "selection_rule": "Lowest validation DR loss across non-control actions"}


def risk_scores(models: FittedModels, frame: pd.DataFrame) -> np.ndarray:
    """Rank by predicted probability of missing the beneficial outcome without treatment."""
    return 1 - models.predict(frame, "t_learner")[0][:, 0]
