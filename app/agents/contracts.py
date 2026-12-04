"""Interfaces for user-level randomized rounds with a binary primary outcome."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Literal, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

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


class OnlineOutcome(FrozenSpec):
    """One outcome of the policy test, with the window after treatment start in which it is counted.

    A weekly outcome is read in every 7-day week from treatment start to end_hours. The label is mature
    end_hours + label_lag_hours after treatment start. `better` says which direction is good; a descriptive
    outcome compares different users in each arm (such as users who ordered) and never raises a flag.
    """
    name: str
    category: Literal["Primary", "Secondary", "Guardrail", "Long-term"]
    label: str = ""                          # short name shown in the outcome chart
    window: str                              # the window in words, for the outcome windows table
    start_hours: int = Field(default=0, ge=0)
    end_hours: int = Field(gt=0)
    weekly: bool = False
    better: Literal["higher", "lower"] = "higher"
    descriptive: bool = False
    table_only: bool = False                 # shown in the table, not in the chart


class OnlineSpec(FrozenSpec):
    assignment_field: str | None = None
    treatment_definition: str = ""           # the policy test's treatment, as LaTeX (plan section 2)
    outcomes: tuple[OnlineOutcome, ...] = ()
    users: int = Field(ge=500)
    minimum_lift: float = Field(ge=0)  # smallest primary lift worth detecting; the test is sized for it
    power: float = Field(default=0.8, gt=0, lt=1)
    harm_margin: float = Field(gt=0)
    long_margin: float = Field(gt=0)
    profit_margin: float = Field(ge=0)
    max_delivery_failure: float = Field(gt=0, lt=1)
    operating_limits: dict[str, float] = Field(default_factory=dict)
    incumbent_action: int = Field(gt=0)
    exploration_share: float = Field(gt=0, lt=0.25)
    holdout_share: float = Field(gt=0, lt=0.25)


class MonitorSpec(FrozenSpec):
    """Thresholds of the stage 9 checks (09_monitor.md). Feature drift above max_psi (round level) is drift;
    above psi_watch it is watched."""
    psi_watch: float = Field(default=0.1, gt=0)
    max_ks: float = Field(default=0.1, gt=0, lt=1)
    max_mix_psi: float = Field(default=0.1, gt=0)            # coupon mix against the online test's candidate arm
    holdout_tolerance: float = Field(default=0.01, gt=0, lt=1)
    propensity_extreme: float = Field(default=0.95, gt=0.5, lt=1)
    max_extreme_share: float = Field(default=0.05, gt=0, lt=1)
    sparse_neighbors: int = Field(default=10, ge=1)
    sparse_quantile: float = Field(default=0.99, gt=0.5, lt=1)
    max_sparse_share: float = Field(default=0.05, gt=0, lt=1)
    max_domain_auc: float = Field(default=0.6, gt=0.5, lt=1)
    extreme_effect_quantile: float = Field(default=0.99, gt=0.5, lt=1)


class SimulatedTrueEffect(FrozenSpec):
    base_lift: float = 0.015
    responsive_lift: float = 0.080
    low_engagement_penalty: float = 0.028
    high_threshold_penalty: float = 0.014
    coupon_5_multiplier: float = 0.46
    coupon_25_multiplier: float = 1.22
    coupon_25_high_threshold_penalty: float = 0.009
    delivery_probability: float = Field(default=0.985, ge=0, le=1)


class SimulatedRetentionEffect(FrozenSpec):
    """Post-campaign ordering in the simulator, and the planted coupon effect on it.

    Without a coupon a customer completes exp(intercept + orders_90d_weight·log(1 + orders_90d)
    + orders_28d_weight·log(1 + orders_28d) + member_weight·member) × Z orders in the 30 days after the
    campaign, with Z ~ Gamma(heterogeneity_shape) of mean 1, and later_rate_ratio times that rate on days 31–90.
    A delivered coupon multiplies the rate by 1 + scale × (carryover_lift + new_customer_habit_lift for new and
    dormant customers, or − established_pull_forward for active customers), with scale coupon_5_multiplier, 1 or
    coupon_25_multiplier. On days 31–90 only `persistence` of that change remains.
    """

    intercept: float = -1.2
    orders_90d_weight: float = 0.5
    orders_28d_weight: float = 0.53
    member_weight: float = 0.2
    heterogeneity_shape: float = Field(default=2.0, gt=0)
    later_rate_ratio: float = Field(default=0.7, gt=0)
    carryover_lift: float = 0.06
    new_customer_habit_lift: float = 0.10
    established_pull_forward: float = 0.08
    coupon_5_multiplier: float = Field(default=0.4, ge=0)
    coupon_25_multiplier: float = Field(default=1.5, ge=0)
    persistence: float = Field(default=0.5, ge=0, le=1)
    # Planned no-coupon 30-day reorder rate among campaign orderers, by lifecycle; a test checks the simulator.
    no_coupon_reorder_rate_30d: dict[str, float] = Field(default_factory=dict)
    sources: tuple[str, ...] = ()  # where the levels and directions come from, shown in the plan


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
    simulated_retention_effect: SimulatedRetentionEffect | None = None
    long_outcome: str
    # The adapter column the pipeline reads as `outcome` (binary, every assigned user) and as `long_outcome`.
    # None keeps the adapter's own default. The adapter rejects a column it cannot produce.
    primary_column: str | None = None
    long_column: str | None = None
    # primary_hours and long_hours are the windows after assignment in which those outcomes mature.
    # campaign_hours is how long the treatment is valid and delivered; it defaults to primary_hours.
    campaign_hours: int | None = Field(default=None, gt=0)
    # First local day of the first campaign, in the city's time zone. When set, a round with no explicit
    # assignment time starts at local midnight of this day, and later cohorts start at local midnight too.
    campaign_start_date: date | None = None
    city_time_zone: str | None = None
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
    # Stage 5 seed stability: training runs with different random seeds (the round's own seed is the first).
    seed_runs: int = Field(default=5, ge=1, le=20)
    planning_baseline: float = Field(gt=0, lt=1)
    planning_treatment_lift: float = Field(gt=0, lt=1)
    min_arm_n: int = Field(ge=20)
    srm_alpha: float = Field(gt=0, lt=0.05)
    max_smd: float = Field(gt=0)
    max_ood: float = Field(gt=0, lt=1)
    max_psi: float = Field(gt=0)
    monitor: MonitorSpec = MonitorSpec()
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
        if self.treatment_hours > self.primary_hours:
            raise ValueError("The campaign window cannot be longer than the primary outcome window.")
        if self.campaign_start_date is not None and self.city_time_zone is None:
            raise ValueError("A campaign start date requires city_time_zone.")
        if self.city_time_zone is not None:
            try:
                ZoneInfo(self.city_time_zone)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(f"Unknown city_time_zone: {self.city_time_zone}") from exc
        reserved = {"user_id", "group", "action", "outcome", "long_outcome", "orders",
                    "gross_value", "cost", "delivered", "redeemed", "policy"}
        if reserved.intersection(self.features):
            raise ValueError("Feature contract contains identifiers or post-assignment fields.")
        targets = (self.targets.north_star, *self.targets.business_goals, *self.targets.guardrails)
        for target in targets:
            if target.setting is not None and not self.has_setting(target.setting):
                raise ValueError(f"Target {target.name!r} names an unknown setting: {target.setting}")
        return self

    @property
    def treatment_hours(self) -> int:
        """Hours after assignment in which the treatment is delivered and valid."""
        return self.campaign_hours or self.primary_hours

    @property
    def campaign_start_time(self) -> pd.Timestamp | None:
        """The plan's first assignment time (UTC): local midnight of campaign_start_date."""
        if self.campaign_start_date is None:
            return None
        return pd.Timestamp(self.campaign_start_date).tz_localize(self.city_time_zone).tz_convert("UTC")

    @property
    def campaign_end_date(self) -> date | None:
        """Last local day of the first campaign."""
        return campaign_end_date(self.campaign_start_date, self.treatment_hours)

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

    def setting(self, path: str):
        """The value a dotted path such as online.operating_limits.checkout_error names."""
        if not self.has_setting(path):
            raise KeyError(path)
        value = self
        for part in path.split("."):
            value = value[part] if isinstance(value, dict) else getattr(value, part)
        return value


@dataclass
class Trial:
    assignments: pd.DataFrame  # user_id, group, action, propensity, assigned_time
    deliveries: pd.DataFrame  # user_id, delivered, delivered_time, cost
    outcomes: pd.DataFrame  # user_id, outcome, orders, long_outcome, gross_value, outcome_window_end_time, primary/long_available_time
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)  # optional extra tables, e.g. an order log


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
    if isinstance(value, bool) or not isinstance(value, int | float | date):
        raise ValueError(f"Text in the plan may only name numeric or date settings: {{{path}}}")
    return value


def campaign_end_date(start: date | None, campaign_hours: int) -> date | None:
    """Last local day of a campaign that opens at local midnight of `start` and lasts `campaign_hours`."""
    if start is None:
        return None
    last_moment = datetime.combine(start, time()) + timedelta(hours=campaign_hours) - timedelta(seconds=1)
    return last_moment.date()


def _shown(value: float | date, style: str | None) -> str:
    if isinstance(value, date):
        return value.isoformat()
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
    # Text may also name campaign_end_date, which follows from the start date and the campaign length.
    lookup = dict(plan)
    if isinstance(plan.get("campaign_start_date"), date):
        hours = plan.get("campaign_hours") or plan["primary_hours"]
        lookup["campaign_end_date"] = campaign_end_date(plan["campaign_start_date"], hours)
    return RoundSpec.model_validate(fill_settings(plan, lookup))


def round_dates(spec: RoundSpec, first_at: pd.Timestamp) -> tuple[pd.Timestamp, ...]:
    """First assignment, first read, policy-test assignment, final read and next snapshot cutoff (UTC)."""
    if first_at.tzinfo is None:
        raise ValueError("The assignment date requires a timezone.")
    first_at = first_at.tz_convert("UTC")
    mature = pd.Timedelta(hours=spec.long_hours + spec.label_lag_hours)
    first_read = first_at + mature
    online_at = _next_start(spec, first_read)
    final_read = online_at + mature
    return first_at, first_read, online_at, final_read, _next_start(spec, final_read)


def _next_start(spec: RoundSpec, after: pd.Timestamp) -> pd.Timestamp:
    """One day after `after`. With a city time zone, the local midnight that starts the next local day, so every
    cohort's campaign covers whole local days like the plan's first campaign."""
    if spec.city_time_zone is None:
        return after + pd.Timedelta(days=1)
    local = after.tz_convert(spec.city_time_zone)
    return (local.normalize() + pd.DateOffset(days=1)).tz_convert("UTC")
