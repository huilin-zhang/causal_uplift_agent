"""Interfaces for user-level randomized rounds with a binary primary outcome."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

KEY = "user_id"  # one row per user in every snapshot and trial table


class RoundBlocked(ValueError):
    """A data gate stopped an otherwise recordable round."""


class FrozenSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Action(FrozenSpec):
    name: str
    probability: float = Field(gt=0, lt=1)


class Summary(FrozenSpec):
    question: str
    hypothesis: str = ""
    decision: str = ""
    background: str = ""
    question_details: str = ""


class TreatmentSpec(FrozenSpec):
    definition: str
    unit: str
    control: str
    held_out: str = ""
    assignment_field: str | None = None


class Target(FrozenSpec):
    """One business target. `setting` is the dotted path of the plan value that the pipeline checks."""

    name: str
    rule: str
    setting: str | None = None


class Targets(FrozenSpec):
    north_star: Target
    business_goals: tuple[Target, ...] = Field(min_length=1)
    guardrails: tuple[Target, ...] = Field(min_length=1)


class OnlineSpec(FrozenSpec):
    assignment_field: str | None = None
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


class SimulatedTrueEffect(FrozenSpec):
    base_lift: float = 0.015
    responsive_lift: float = 0.080
    low_engagement_penalty: float = 0.028
    high_threshold_penalty: float = 0.014
    coupon_5_multiplier: float = 0.46
    coupon_25_multiplier: float = 1.22
    coupon_25_high_threshold_penalty: float = 0.009
    delivery_probability: float = Field(default=0.985, ge=0, le=1)


class RoundSpec(FrozenSpec):
    experiment_id: str = Field(pattern=r"^[a-z][a-z0-9_]+$")
    name: str
    adapter: str
    plan_version: str
    summary: Summary
    treatment: TreatmentSpec
    metrics: dict[str, str] = Field(min_length=1)  # metric name -> definition
    targets: Targets
    seed: int
    first_users: int = Field(ge=500)
    first_holdout_share: float = Field(gt=0, lt=0.25)
    actions: tuple[Action, ...] = Field(min_length=2)
    primary: str
    metric_matrix: str = ""
    follow_up_plan: str = ""
    index_inputs: dict[str, str] = Field(default_factory=dict)
    simulated_true_effect: SimulatedTrueEffect | None = None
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
    # Threshold policy in stage 6: act when the best predicted uplift exceeds this probability.
    effect_threshold: float = Field(default=0.03, gt=0, lt=1)
    weekly_users: int = Field(default=20_000, ge=1_000)
    monitoring_weeks: int = Field(default=6, ge=1, le=26)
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
        targets = (self.targets.north_star, *self.targets.business_goals, *self.targets.guardrails)
        for target in targets:
            if target.setting is not None and not self.has_setting(target.setting):
                raise ValueError(f"Target {target.name!r} names an unknown setting: {target.setting}")
        return self

    def has_setting(self, path: str) -> bool:
        """True when a dotted path such as online.operating_limits.checkout_error names a value here."""
        value = self
        for part in path.split("."):
            if isinstance(value, dict) and part in value:
                value = value[part]
            elif isinstance(value, BaseModel) and part in type(value).model_fields:
                value = getattr(value, part)
            else:
                return False
        return True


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


# A text field in plan.yaml may name a setting, e.g. "valid for {primary_hours} hours" or
# "lower bound >= +{online.minimum_lift:pp}". The value is filled in when the plan is loaded, so every
# number is typed once and the text cannot disagree with it.
PLACEHOLDER = re.compile(
    r"(?<!\\begin)(?<!\\end)(?<!\\text)(?<!\\mathrm)\{([A-Za-z_][\w.]*)(?::(%|pp|\$|days|,))?\}"
)


def _setting(plan: dict, path: str):
    value = plan
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"Text in the plan names an unknown setting: {{{path}}}")
        value = value[part]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Text in the plan may only name numeric settings: {{{path}}}")
    return value


def _shown(value: float, style: str | None) -> str:
    if style == "%":
        return f"{value * 100:g}%"
    if style == "pp":
        return f"{value * 100:g} pp"
    if style == "$":
        return f"${value:,.2f}"
    if style == "days":
        return f"{value / 24:g} days"
    if style == ",":
        return f"{value:,}"
    return f"{value:g}"


def fill_settings(value, plan: dict):
    """Replace {setting} names in every text of the plan with the setting's value."""
    if isinstance(value, str):
        return PLACEHOLDER.sub(lambda m: _shown(_setting(plan, m[1]), m[2]), value)
    if isinstance(value, dict):
        return {key: fill_settings(item, plan) for key, item in value.items()}
    if isinstance(value, list):
        return [fill_settings(item, plan) for item in value]
    return value


def load_spec(path: Path) -> RoundSpec:
    import yaml

    with path.open(encoding="utf-8") as handle:
        plan = yaml.safe_load(handle)
    return RoundSpec.model_validate(fill_settings(plan, plan))


def round_dates(spec: RoundSpec, first_at: pd.Timestamp) -> tuple[pd.Timestamp, ...]:
    """First assignment, first read, policy-test assignment, final read and next snapshot cutoff (UTC)."""
    if first_at.tzinfo is None:
        raise ValueError("The assignment date requires a timezone.")
    first_at = first_at.tz_convert("UTC")
    mature = pd.Timedelta(hours=spec.long_hours + spec.label_lag_hours)
    first_read = first_at + mature
    online_at = first_read + pd.Timedelta(days=1)
    final_read = online_at + mature
    return first_at, first_read, online_at, final_read, final_read + pd.Timedelta(days=1)
