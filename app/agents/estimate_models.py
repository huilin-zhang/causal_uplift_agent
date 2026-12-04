"""Estimate · fits the uplift candidates (constant, cluster, tree, S/T/X-learner, causal forest) and the risk model."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, export_text

from app.agents.contracts import RoundSpec
from app.causal.learners import KMeansUplift, Propensity, TLearner, XLearner, _clf, _reg

MODEL_NAMES = ("constant", "cluster", "s_learner", "t_learner", "x_learner", "uplift_tree", "causal_forest")

TREE = {"n_jobs": 2, "n_estimators": 120, "min_child_samples": 100}
# Causal forest: trees, users per leaf, share of train rows per tree, cross-fitting folds, outcome-model trees.
FOREST = {"n_estimators": 200, "min_samples_leaf": 100, "max_samples": 0.45, "cv": 2, "outcome_trees": 80}

COMPLEXITY = ("constant", "cluster", "uplift_tree", "s_learner", "t_learner", "x_learner", "causal_forest")

DESCRIPTIONS = {
    "constant": ("Constant effect", "Same train-set A/B difference for every user. The no-targeting reference."),
    "cluster": ("k-means segment uplift", "Six k-means clusters on pre-treatment features; each cluster gets its own A/B difference."),
    "s_learner": ("S-Learner", "One LightGBM outcome model with the action as an input. Score each user once per action and subtract the control score."),
    "t_learner": ("T-Learner", "One LightGBM outcome model per arm. Effect is the arm model minus the shared control model."),
    "x_learner": ("X-Learner", "T-Learner outcome models, imputed individual effects, then effect models blended by the known 50/50 pair propensity."),
    "uplift_tree": ("Uplift tree (honest)", "Depth-4 tree on the transformed outcome, grown on half of train; leaf effects re-estimated on the other half."),
    "causal_forest": ("Causal forest", "econml CausalForestDML with a multi-valued treatment and the known prior propensity; honest splitting."),
}

class UpliftTree:
    """Honest transformed-outcome tree for one action against control.

    With known pair propensity e = 0.5, Z = Y (T - e) / (e (1 - e)) has E[Z | x] = tau(x), so a regression
    tree on Z splits where the effect differs. The tree is grown on one half of the training rows and each
    leaf's effect is re-estimated as a difference in means on the other half (Athey and Imbens 2016).
    """

    MIN_ARM = 20  # a leaf with fewer estimation users in either arm gets the overall difference

    def __init__(self, seed: int, depth: int = 4, leaf: int = 500):
        self.tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=seed)
        self.seed = seed

    def fit(self, x: pd.DataFrame, treated: np.ndarray, y: np.ndarray) -> UpliftTree:
        treated, y = np.asarray(treated, bool), np.asarray(y, float)
        rng = np.random.default_rng(self.seed)
        grow = rng.random(len(y)) < 0.5
        e = treated.mean()
        z = y * (treated - e) / (e * (1 - e))
        self.tree.fit(x[grow], z[grow])
        leaves = self.tree.apply(x[~grow])
        overall = y[~grow][treated[~grow]].mean() - y[~grow][~treated[~grow]].mean()
        self.leaf_effect = {}
        self.leaf_support = {}
        for leaf in np.unique(self.tree.apply(x)):
            rows = leaves == leaf
            t_rows, c_rows = rows & treated[~grow], rows & ~treated[~grow]
            n_t, n_c = int(t_rows.sum()), int(c_rows.sum())
            self.leaf_support[int(leaf)] = (n_t, n_c)
            # A leaf without estimation support falls back to the overall difference.
            self.leaf_effect[int(leaf)] = (float(y[~grow][t_rows].mean() - y[~grow][c_rows].mean())
                                           if min(n_t, n_c) >= self.MIN_ARM else float(overall))
        self.features = list(x.columns)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.array([self.leaf_effect[int(leaf)] for leaf in self.tree.apply(x)])

    def rules(self) -> str:
        return export_text(self.tree, feature_names=self.features, decimals=1)


@dataclass
class FittedModels:
    features: tuple[str, ...]
    arm_models: list[TLearner]
    cluster_models: list[KMeansUplift]
    x_models: list[XLearner]
    gross_models: list
    cost_models: list
    means: np.ndarray
    s_model: object = None
    trees: list = field(default_factory=list)
    forest: object = None
    selected: str = "constant"

    @property
    def available(self) -> tuple[str, ...]:
        return tuple(name for name in MODEL_NAMES if name != "causal_forest" or self.forest is not None)

    def _s_effects(self, x: pd.DataFrame) -> np.ndarray:
        scores = []
        for arm in range(len(self.means) + 1):
            scores.append(self.s_model.predict_proba(x.assign(action=arm))[:, 1])
        scores = np.column_stack(scores)
        return scores[:, 1:] - scores[:, :1]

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
        elif name == "x_learner":
            effects = np.column_stack([-model.predict(x) for model in self.x_models])
        elif name == "s_learner":
            effects = self._s_effects(x)
        elif name == "uplift_tree":
            effects = np.column_stack([tree.predict(x) for tree in self.trees])
        elif name == "causal_forest":
            values = x.to_numpy(float)
            effects = np.column_stack([self.forest.effect(values, T0=0, T1=arm).ravel()
                                       for arm in range(1, len(self.means) + 1)])
        else:
            raise ValueError(f"Unknown model {name!r}.")
        mu = np.column_stack([baseline, np.clip(baseline[:, None] + effects, 0, 1)])
        return mu, mu - baseline[:, None]

    def outcome(self, frame: pd.DataFrame, name: str) -> np.ndarray:
        """The model's own predicted outcome probability under each action (n, actions).

        Only the S- and T-Learner model the outcome itself. T-Learner: column 0 is the control model of the first
        pair (the pairs fit it on the same users with the same seed), column k the treated model of pair k.
        S-Learner: the one model with its action input set to each action.
        """
        x = frame[list(self.features)]
        if name == "t_learner":
            return np.column_stack([self.arm_models[0].m0.predict_proba(x)[:, 1],
                                    *(model.m1.predict_proba(x)[:, 1] for model in self.arm_models)])
        if name == "s_learner":
            return np.column_stack([self.s_model.predict_proba(x.assign(action=arm))[:, 1]
                                    for arm in range(len(self.means) + 1)])
        raise ValueError(f"{name!r} does not model the outcome itself.")

    def forest_interval(self, frame: pd.DataFrame, arm: int) -> tuple[np.ndarray, np.ndarray] | None:
        if self.forest is None:
            return None
        low, high = self.forest.effect_interval(frame[list(self.features)].to_numpy(float), T0=0, T1=arm, alpha=0.05)
        return low.ravel(), high.ravel()

    def economics(self, frame: pd.DataFrame, limits: np.ndarray,
                  name: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(extra gross value, expected coupon cost, predicted effect of model `name`; the selected model if None)."""
        x = frame[list(self.features)]
        gross = np.column_stack([model.predict(x) for model in self.gross_models])
        cost = np.column_stack([np.zeros(len(x))] + [model.predict(x) for model in self.cost_models])
        return gross - gross[:, :1], np.clip(cost, 0, limits), self.predict(frame, name)[1]


def split(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, ...]:
    train, rest = train_test_split(frame, test_size=0.4, random_state=seed, stratify=frame["group"])
    validation, test = train_test_split(rest, test_size=0.5, random_state=seed + 1, stratify=rest["group"])
    return tuple(part.sort_values("user_id").reset_index(drop=True) for part in (train, validation, test))


def _forest(train: pd.DataFrame, spec: RoundSpec):
    from econml.dml import CausalForestDML
    from sklearn.dummy import DummyClassifier

    # Randomized with equal shares in every stratum: the class prior is the exact propensity.
    forest = CausalForestDML(model_y=_reg(spec.seed, {**TREE, "n_estimators": FOREST["outcome_trees"]}),
                             model_t=DummyClassifier(strategy="prior"), discrete_treatment=True,
                             n_estimators=FOREST["n_estimators"], min_samples_leaf=FOREST["min_samples_leaf"],
                             max_samples=FOREST["max_samples"], cv=FOREST["cv"], random_state=spec.seed, n_jobs=2)
    forest.fit(train["outcome"].to_numpy(float), train["group"].to_numpy(int),
               X=train[list(spec.features)].to_numpy(float))
    # Parallel prediction sums trees in a varying order, so repeated scores differ by ~1e-16 and the
    # frozen-model parity check fails. Predict on one thread so scores are reproducible.
    forest.n_jobs = 1
    for model in (forest.model_cate, *getattr(forest.model_cate, "estimators_", [])):
        model.n_jobs = 1
    return forest


def fit_models(train: pd.DataFrame, spec: RoundSpec, *, forest: bool = True) -> FittedModels:
    x = train[list(spec.features)]
    treatment = train["group"].to_numpy()
    y = train["outcome"].to_numpy()
    for arm in range(len(spec.actions)):
        if len(np.unique(y[treatment == arm])) != 2:
            raise ValueError(f"Training arm {arm} requires both outcomes.")
    arm_models, cluster_models, x_models, gross_models, cost_models, trees, means = [], [], [], [], [], [], []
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
        trees.append(UpliftTree(spec.seed + arm).fit(x[pairs], pair_t, y[pairs]))
        means.append(y[mask].mean() - y[treatment == 0].mean())
    # The action is a plain integer input so the trees can split on it and interact it with features.
    s_model = _clf(spec.seed, TREE).fit(x.assign(action=treatment), y)
    return FittedModels(spec.features, arm_models, cluster_models, x_models, gross_models, cost_models,
                        np.array(means), s_model=s_model, trees=trees,
                        forest=_forest(train, spec) if forest else None)


def risk_scores(models: FittedModels, frame: pd.DataFrame) -> np.ndarray:
    """Rank by predicted probability of missing the beneficial outcome without treatment."""
    return 1 - models.predict(frame, "t_learner")[0][:, 0]
