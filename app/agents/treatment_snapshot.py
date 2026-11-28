"""Treatment · the user snapshot: who is eligible, and what was known at decision time."""

from __future__ import annotations

import pandas as pd

from app.agents.contracts import RoundSpec

CATEGORIES = ("lifecycle", "prior_order_count_90d", "threshold_band", "member")

def iso(value) -> str | None:
    return None if pd.isna(value) else pd.Timestamp(value).isoformat()


def describe_snapshot(frame: pd.DataFrame, spec: RoundSpec, cutoff: pd.Timestamp, screening: dict | None = None) -> dict:
    features = list(spec.features)
    values = frame[features].astype(float)
    quantiles = values.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    summary = [{"feature": name, "count": int(values[name].notna().sum()),
                "missing_share": float(values[name].isna().mean()), "mean": float(values[name].mean()),
                "sd": float(values[name].std()), "min": float(values[name].min()),
                **{f"p{int(q * 100)}": float(quantiles.loc[q, name]) for q in quantiles.index},
                "max": float(values[name].max())} for name in features]
    categorical = {name: {str(k): int(v) for k, v in frame[name].value_counts().sort_index().items()}
                   for name in CATEGORIES if name in frame}
    sample = frame.sort_values("user_id").head(12)
    columns = ["user_id", "lifecycle", "threshold_usd", *features, "feature_time", "available_time"]
    rows = []
    for record in sample[columns].to_dict("records"):
        rows.append({key: iso(value) if key in ("feature_time", "available_time") else
                     (value.item() if hasattr(value, "item") else value) for key, value in record.items()})
    lag = (cutoff - frame["available_time"]).dt.total_seconds() / 3600
    flow = {"screened": int(len(frame) + sum((screening or {}).values())), "excluded": screening or {},
            "eligible": int(len(frame))}
    return {"summary": summary, "categorical": categorical, "sample_rows": rows, "cohort_flow": flow,
            "feature_time": {"min": iso(frame["feature_time"].min()), "max": iso(frame["feature_time"].max())},
            "available_time": {"min": iso(frame["available_time"].min()), "max": iso(frame["available_time"].max())},
            "hours_before_cutoff": {"min": float(lag.min()), "max": float(lag.max())},
            "unique_keys": int(frame["user_id"].nunique())}
