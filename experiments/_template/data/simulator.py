"""Data source for {{experiment_id}}, named by `adapter` in plan/plan.yaml.

The pipeline calls these four methods and never looks inside them (see app/agents/contracts.py,
ExperimentAdapter). experiments/coupon_30d_retention/data/simulator.py is a complete example.
Describe how the data is generated in data_generation.md next to this file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.agents.contracts import RoundSpec, Trial


class Simulator:
    def __init__(self, spec: RoundSpec):
        self.spec = spec

    def snapshot(self, stage: str, n: int, seed: int, cutoff: pd.Timestamp,
                 previous: pd.DataFrame | None = None) -> pd.DataFrame:
        """n users at a cutoff (stage: first, online, refresh or week): user_id, stratum, feature_time,
        available_time, every feature and segment in the plan."""
        raise NotImplementedError("Write the user snapshot for {{experiment_id}}.")

    def limits(self, snapshot: pd.DataFrame) -> np.ndarray:
        """Cost of each action per user: one column per action, 0 for control, infinity if not allowed."""
        raise NotImplementedError("Write the action costs for {{experiment_id}}.")

    def observe(self, snapshot: pd.DataFrame, assignments: pd.DataFrame, seed: int) -> Trial:
        """Outcomes of the assigned actions: deliveries and outcome tables (see the coupon simulator)."""
        raise NotImplementedError("Write the outcome generation for {{experiment_id}}.")

    def truth(self, snapshot: pd.DataFrame) -> np.ndarray | None:
        """True expected primary outcome per user and action, when the data is simulated."""
        return None
