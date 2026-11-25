"""Interfaces for user-level randomized rounds with a binary primary outcome."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import ROOT


class FrozenSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Action(FrozenSpec):
    name: str
    probability: float = Field(gt=0, lt=1)


class OnlineSpec(FrozenSpec):
    users: int = Field(ge=500)
    minimum_lift: float = Field(ge=0)
    harm_margin: float = Field(gt=0)
    long_margin: float = Field(gt=0)
    profit_margin: float = Field(ge=0)
    max_delivery_failure: float = Field(gt=0, lt=1)
    operating_limits: dict[str, float] = Field(default_factory=dict)
    incumbent_action: int = Field(gt=0)
    exploration_share: float = Field(gt=0, lt=0.25)
    holdout_share: float = Field(gt=0, lt=0.25)


class RoundSpec(FrozenSpec):
    experiment_id: str = Field(pattern=r"^[a-z][a-z0-9_]+$")
    name: str
    adapter: str
    plan: str
    plan_version: str
    seed: int
    first_users: int = Field(ge=500)
    first_holdout_share: float = Field(gt=0, lt=0.25)
    actions: tuple[Action, ...] = Field(min_length=2)
    primary: str
    long_outcome: str
    primary_hours: int = Field(gt=0)
    long_hours: int = Field(gt=0)
    label_lag_hours: int = Field(ge=0)
    features: tuple[str, ...] = Field(min_length=1)
    feature_version: str
    cuped: str
    segments: tuple[str, ...] = ()
    coverage: float = Field(gt=0, le=1)
    budget_per_user: float = Field(gt=0)
    bootstrap_reps: int = Field(ge=100, le=10_000)
    planning_baseline: float = Field(gt=0, lt=1)
    planning_treatment_lift: float = Field(gt=0, lt=1)
    min_arm_n: int = Field(ge=20)
    srm_alpha: float = Field(gt=0, lt=0.05)
    max_smd: float = Field(gt=0)
    max_ood: float = Field(gt=0, lt=1)
    max_psi: float = Field(gt=0)
    online: OnlineSpec
    simulation: bool

    @model_validator(mode="after")
    def check_design(self) -> RoundSpec:
        if not np.isclose(sum(a.probability for a in self.actions), 1):
            raise ValueError("Action probabilities must sum to one.")
        if self.online.incumbent_action >= len(self.actions):
            raise ValueError("Incumbent action must exist in the catalog.")
        if any(not 0 < limit < 1 for limit in self.online.operating_limits.values()):
            raise ValueError("Operating limits must be proportions.")
        if len(set(self.features)) != len(self.features) or self.long_hours < self.primary_hours:
            raise ValueError("Require unique features and a valid long window.")
        reserved = {"user_id", "group", "action", "outcome", "long_outcome", "orders",
                    "gross_value", "cost", "delivered", "redeemed", "policy"}
        if reserved.intersection(self.features):
            raise ValueError("Feature contract contains identifiers or post-assignment fields.")
        if not (ROOT / self.plan).resolve().is_relative_to(ROOT / "docs" / "experiment"):
            raise ValueError("Plan must be inside docs/experiment.")
        return self


@dataclass
class Trial:
    assignments: pd.DataFrame  # user_id, group, action, propensity, assigned_at
    deliveries: pd.DataFrame  # user_id, delivered, delivered_at, cost
    outcomes: pd.DataFrame  # user_id, outcome, orders, long_outcome, gross_value, maturity timestamps


class ExperimentAdapter(Protocol):
    def snapshot(self, stage: str, n: int, seed: int, cutoff: pd.Timestamp,
                 previous: pd.DataFrame | None = None) -> pd.DataFrame: ...

    def limits(self, snapshot: pd.DataFrame) -> np.ndarray:
        """One column per action. Zero for control, infinity for a disallowed action."""
        ...

    def observe(self, snapshot: pd.DataFrame, assignments: pd.DataFrame, seed: int) -> Trial: ...

    def truth(self, snapshot: pd.DataFrame) -> np.ndarray | None:
        """Synthetic expected outcome for each assigned action, when available."""
        ...


def load_spec(path: Path) -> RoundSpec:
    import yaml

    with path.open(encoding="utf-8") as handle:
        return RoundSpec.model_validate(yaml.safe_load(handle))
