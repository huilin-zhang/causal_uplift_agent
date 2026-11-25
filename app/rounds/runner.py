"""Deterministic round orchestration. Experiment adapters supply data and delivery."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.core.config import CONFIG_DIR, ROOT, get_settings
from app.rounds.contracts import ExperimentAdapter, RoundSpec, load_spec
from app.rounds.evidence import (
    active_release,
    build_directory,
    digest,
    provenance,
    read_json,
    save_frame,
    save_trial,
    verify,
    write_json,
)
from app.rounds.models import fit_models, select_model, split
from app.rounds.online import monitor, run_online
from app.rounds.policy import evaluate_policy, model_scorecard, policy_arrays
from app.rounds.report import markdown
from app.rounds.trial import audit, design_power, randomize, read_treatment, snapshot_report, support


class RoundBlocked(ValueError):
    """A data gate stopped an otherwise recordable round."""


def registry() -> dict[str, RoundSpec]:
    result = {}
    for path in sorted((CONFIG_DIR / "experiments").glob("*.yaml")):
        spec = load_spec(path)
        if path.stem != spec.experiment_id or spec.experiment_id in result:
            raise ValueError(f"Experiment registry entry does not match its file: {path.name}")
        result[spec.experiment_id] = spec
    return result


def adapter_for(spec: RoundSpec) -> ExperimentAdapter:
    module, factory = spec.adapter.split(":", 1)
    return getattr(importlib.import_module(module), factory)(spec)


def release_root() -> Path:
    return Path(get_settings()["paths"]["artifacts"]) / "rounds"


def _snapshot(frame: pd.DataFrame, spec: RoundSpec, at: pd.Timestamp) -> dict:
    report = snapshot_report(frame, spec, at)
    if report["status"] != "pass":
        raise RoundBlocked(f"Snapshot contract failed. {json.dumps(report, default=str)}")
    return report


def _mlflow(spec: RoundSpec, model_path: Path, report_path: Path, record: dict) -> dict:
    from app.services.registry import log_and_register

    cfg = get_settings()
    cfg = {**cfg, "mlflow": {**cfg["mlflow"], "model_name": f"{spec.experiment_id}-uplift",
                            "experiment": f"{spec.experiment_id}-rounds"}}
    evaluation = record["evaluation"]["models"][record["model_selection"]["selected"]]
    return log_and_register(model_path, {"release": record["release_id"], "seed": spec.seed,
                                         "learner": record["model_selection"]["selected"]},
                            {key: evaluation[key] for key in ("factual_auc", "factual_log_loss", "qini", "auuc")},
                            report_path, cfg, promote=False)


def run_round(spec: RoundSpec, adapter: ExperimentAdapter, root: Path, release_id: str,
              first_at: pd.Timestamp, *, enable_mlflow: bool = False) -> Path:
    if first_at.tzinfo is None:
        raise ValueError("The assignment date requires a timezone.")
    first_at = first_at.tz_convert("UTC")
    mature = pd.Timedelta(hours=spec.long_hours + spec.label_lag_hours)
    first_read = first_at + mature
    online_at = first_read + pd.Timedelta(days=1)
    final_read = online_at + mature
    next_at = final_read + pd.Timedelta(days=1)
    parent = active_release(root, spec.experiment_id)
    plan = ROOT / spec.plan
    with build_directory(root, spec.experiment_id, release_id) as (folder, destination):
        stages = {}
        record = {"release_id": release_id, "round_id": f"{spec.experiment_id}-{first_at.strftime('%Y%m%dT%H%M%SZ')}",
                  "experiment_id": spec.experiment_id, "name": spec.name, "simulation": spec.simulation,
                  "primary": spec.primary, "long_outcome": spec.long_outcome, "read_at": final_read.isoformat(),
                  "actions": [a.name for a in spec.actions], "stages": stages, "decision": "investigate"}
        write_json(folder / "spec.json", spec.model_dump(mode="json"))
        (folder / "plan.md").write_bytes(plan.read_bytes())
        write_json(folder / "runtime.json", provenance())
        try:
            _execute(spec, adapter, folder, record, (first_at, first_read, online_at, final_read, next_at))
        except RoundBlocked as exc:
            record["blocked_reason"] = str(exc)
            record["decision"] = "investigate"
        stages["Version control and evidence"] = {"status": "recorded", "manifest": "manifest.json",
                                                  "parent": parent, "rollback": parent}
        offline = record.get("offline_policy", {})
        relative_profit = offline.get("profit_difference", {}).get("lower")
        gates = {"data_checks": "blocked_reason" not in record,
                 "offline_policy_evaluated": "offline_policy" in record,
                 "offline_profit_noninferiority": relative_profit is not None and relative_profit >= -spec.online.profit_margin,
                 "online_and_guardrail_evidence": record["decision"] == "advance",
                 "monitoring_healthy": record.get("monitoring", {}).get("status") == "pass"}
        record["release_gates"] = gates
        write_json(folder / "round.json", record)
        (folder / "report.md").write_text(markdown(record), encoding="utf-8")
        version = _mlflow(spec, folder / "model.joblib", folder / "round.json", record) if (
            enable_mlflow and "evaluation" in record) else None
        manifest = {"experiment_id": spec.experiment_id, "release_id": release_id, "round_id": record["round_id"],
                    "parent_release": parent, "rollback_release": parent, "simulation": spec.simulation,
                    "decision": record["decision"], "gates_passed": all(gates.values()), "mlflow": version,
                    "plan_reference": spec.plan, "plan_version": spec.plan_version,
                    "feature_version": spec.feature_version, "estimator": record.get("model_selection", {}).get("selected"),
                    "policy_reference": "spec.json", "optimizer": "greedy value per reserved cost",
                    "outcome_version": spec.plan_version,
                    "training_snapshot": "train.csv.gz" if (folder / "train.csv.gz").is_file() else None,
                    "evaluation_snapshot": "test.csv.gz" if (folder / "test.csv.gz").is_file() else None,
                    "monitoring_reference": "round.json#monitoring" if "monitoring" in record else None,
                    "artifacts": {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()}}
        write_json(folder / "manifest.json", manifest)
    verify(destination)
    from app.rounds.language import remember

    remember(destination, root)
    return destination


def _execute(spec: RoundSpec, adapter: ExperimentAdapter, folder: Path, record: dict, dates: tuple) -> None:
    first_at, first_read, online_at, final_read, next_at = dates
    stages = record["stages"]
    initial = adapter.snapshot("first", spec.first_users, spec.seed, first_at).sort_values("user_id")
    stages["User snapshot"] = _snapshot(initial, spec, first_at)
    if not np.isfinite(adapter.limits(initial)).all():
        raise RoundBlocked("The common-action experiment requires support for every action in its eligible population.")
    save_frame(folder, "first_snapshot", initial)
    shares = {-1: spec.first_holdout_share, **{arm: action.probability * (1 - spec.first_holdout_share)
                                               for arm, action in enumerate(spec.actions)}}
    assigned = randomize(initial, shares, spec.seed + 2, first_at)
    assigned["action"] = assigned["group"].clip(lower=0)
    trial = adapter.observe(initial, assigned.copy(), spec.seed + 3)
    save_trial(folder, "first", trial)
    stages["Treatment"] = {"status": "recorded", "shares_eligible": shares, "primary_window_h": spec.primary_hours,
                           "main_action_probabilities": {i: item.probability for i, item in enumerate(spec.actions)},
                           "design_power": design_power(int(min(shares[i] for i in range(len(spec.actions))) * len(initial)),
                                                        spec.planning_baseline, spec.planning_treatment_lift,
                                                        0.05 / (len(spec.actions) - 1))}
    diagnostics, joined = audit(initial, assigned, trial, shares, spec, first_read)
    stages["Data diagnostics"] = diagnostics
    if diagnostics["status"] != "pass":
        raise RoundBlocked(f"First experiment data audit returned {diagnostics['status']}.")
    record["treatment"] = read_treatment(joined, spec)
    main = joined[joined["group"].ge(0)].copy()
    main["propensity"] = main["group"].map({i: item.probability for i, item in enumerate(spec.actions)})
    train, validation, test = split(main, spec.seed + 4)
    for name, frame in (("train", train), ("validation", validation), ("test", test)):
        save_frame(folder, name, frame)
    try:
        models = fit_models(train, spec)
    except ValueError as exc:
        raise RoundBlocked(str(exc)) from exc
    stages["Estimator"] = {"status": "pass", "splits": {"train": len(train), "validation": len(validation),
                                                        "test": len(test)}, "feature_order": list(spec.features)}
    record["model_selection"] = select_model(models, validation)
    joblib.dump(models, folder / "model.joblib", compress=3)
    outside, heldout_support = support(train, test, spec.features)
    evaluation = model_scorecard(models, test, spec, adapter.truth(test) if spec.simulation else None, outside)
    record["evaluation"] = evaluation
    stages["Evaluator"] = {"status": "pass", "support": heldout_support, **record["model_selection"]}
    stages["Policy"] = {"status": "recorded", "objective": "Maximize expected incremental gross value less cost for actions with positive primary uplift",
                        "incumbent": "Control risk ranking with a fixed action",
                        "coverage_cap": spec.coverage, "fallback": "Control"}
    limits = adapter.limits(test)
    candidate, candidate_plan = policy_arrays(models, test, limits, spec, outside)
    incumbent, incumbent_plan = policy_arrays(models, test, limits, spec, outside, incumbent=True)
    record["offline_policy"] = evaluate_policy(test, candidate, incumbent, spec)
    save_frame(folder, "heldout_policy_actions",
               pd.DataFrame({"user_id": test["user_id"], "candidate": candidate, "incumbent": incumbent}))
    stages["Budget optimizer"] = {"status": "pass", "candidate": candidate_plan, "incumbent": incumbent_plan}

    online = adapter.snapshot("online", spec.online.users, spec.seed + 105, online_at).sort_values("user_id")
    if set(online["user_id"]) & set(initial["user_id"]):
        raise RoundBlocked("Policy test shares users with the first randomized treatment.")
    _snapshot(online, spec, online_at)
    downloaded = joblib.load(folder / "model.joblib")
    if not np.array_equal(models.predict(online)[1], downloaded.predict(online)[1]):
        raise RoundBlocked("Frozen model failed shadow scoring parity.")
    save_frame(folder, "online_snapshot", online)
    online_trial, online_report = run_online(online, train, models, adapter, spec, online_at, final_read)
    save_trial(folder, "online", online_trial)
    record.update(online=online_report, decision=online_report["decision"])
    stages["Online policy test"] = {"status": online_report["decision"], "population": len(online),
                                    "shadow_scoring_parity": True,
                                    "assigned_at": online_at.isoformat(), "final_read": final_read.isoformat()}

    exposure = online.merge(online_trial.deliveries[["user_id", "delivered", "delivered_at"]], on="user_id")
    refreshed = adapter.snapshot("refresh", len(online), spec.seed + 115, next_at, exposure).sort_values("user_id")
    stages["Update user snapshot"] = _snapshot(refreshed, spec, next_at)
    save_frame(folder, "refreshed_snapshot", refreshed)
    retained = int(refreshed["user_id"].isin(online["user_id"]).sum())
    stages["Update user snapshot"].update(retained=retained, entering=len(refreshed) - retained,
                                          leaving=len(online) - retained, previous_read=final_read.isoformat())
    record["monitoring"] = monitor(train, refreshed, online_report, models, spec)
    stages["Production monitoring"] = {"status": record["monitoring"]["status"]}


def score_release(folder: Path, rows: list[dict], cutoff: pd.Timestamp) -> dict:
    if cutoff.tzinfo is None:
        raise ValueError("Scoring cutoff requires a timezone.")
    manifest = verify(folder, ("model.joblib", "spec.json", "train.csv.gz"))
    spec = RoundSpec.model_validate(read_json(folder / "spec.json"))
    frame = pd.DataFrame(rows)
    for name in ("feature_at", "available_at"):
        if name in frame:
            frame[name] = pd.to_datetime(frame[name], utc=True, errors="coerce")
    _snapshot(frame, spec, cutoff)
    frame = frame.sort_values("user_id").reset_index(drop=True)
    reference = pd.read_csv(folder / "train.csv.gz", usecols=list(spec.features))
    outside, drift = support(reference, frame, spec.features)
    model = joblib.load(folder / "model.joblib")
    action, plan = policy_arrays(model, frame, adapter_for(spec).limits(frame), spec, outside)
    _, effects = model.predict(frame)
    return {"release": manifest["release_id"], "model": manifest["estimator"], "simulation": spec.simulation,
            "policy": plan, "support": drift,
            "rows": [{"user_id": user, "action": int(action[i]), "effect": float(effects[i, action[i]])}
                     for i, user in enumerate(frame["user_id"])]}
