"""Runs one round through the ten pipeline steps: ETL, Treatment, Data diagnose, Estimate, Evaluate,
Policy, Budget optimize, Online test, Monitor and Record. Experiment adapters supply data and delivery."""

from __future__ import annotations

import json
import logging
import re
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.agents import etl
from app.agents.catalog import (  # noqa: F401  (adapter_for, registry, experiments_root are re-exported)
    adapter_file,
    adapter_for,
    experiment_dir,
    experiments_root,
    plan_path,
    registry,
)
from app.agents.contracts import ExperimentAdapter, RoundBlocked, RoundSpec, round_dates
from app.agents.diagnose import audit, support
from app.agents.estimate_models import fit_models, split
from app.agents.estimate_selection import select_model, uplift_models
from app.agents.evaluate_scorecard import model_scorecard
from app.agents.evaluate_seeds import seed_study
from app.agents.evaluate_value import evaluate_policy
from app.agents.monitor import monitor
from app.agents.online_test import run_online
from app.agents.policy import CANDIDATE_FILE, CandidatePolicy, candidate_from_budget, policy_arrays
from app.agents.record import (
    active_release,
    build_directory,
    data_folder,
    digest,
    journaled,
    provenance,
    read_frame,
    read_json,
    release_folder,
    save_frame,
    save_trial,
    table_file,
    verify,
    write_json,
)
from app.agents.report import RECORD_STEM, REPORT_FORMAT, build_record_stage, build_stages, markdown
from app.agents.report_fmt import label
from app.agents.treatment_assignment import design_power, randomize, read_treatment
from app.core.config import get_settings

logger = logging.getLogger(__name__)


def _mlflow(spec: RoundSpec, folder: Path, record: dict) -> dict:
    """Log the round and every uplift candidate to MLflow, then register the selected model."""
    from app.services.registry import log_round

    cfg = get_settings()
    cfg = {**cfg, "mlflow": {**cfg["mlflow"], "model_name": f"{spec.experiment_id}-uplift",
                            "experiment": f"{spec.experiment_id}-rounds"}}
    candidates = mlflow_candidates(record, spec)
    selection = record["model_selection"]
    params = {"release": record["release_id"], "round": record["round_id"], "seed": spec.seed,
              "plan_version": spec.plan_version, "feature_version": spec.feature_version,
              "first_users": spec.first_users, "online_users": spec.online.users, "coverage": spec.coverage,
              "budget_per_user": spec.budget_per_user, "decision": record["decision"],
              "policy_model": record.get("candidate_policy", {}).get("model"),
              "policy_strategy": record.get("candidate_policy", {}).get("strategy"),
              "policy_cap_share": record.get("candidate_policy", {}).get("cap_share")}
    return log_round(cfg, params, candidates, selection["selected"], folder / "model.joblib",
                     [folder / "round.json", folder / "report.md"], scorer_files=[folder / CANDIDATE_FILE])


def mlflow_candidates(record: dict, spec: RoundSpec) -> dict:
    """What MLflow logs for each uplift candidate, read from round.json (the master copy) and nothing else.

    stages["Estimate"]["uplift_models"] is built once in estimate_selection.uplift_models; its settings become the
    run's params and its validation results and effect spread its metrics, under the same names. Test metrics come
    from round.json's stage 5 scorecard.
    """
    record_models = record["stages"]["Estimate"]["uplift_models"]
    evaluation = record["evaluation"]["models"]
    out = {}
    for item in record_models["candidates"]:
        name, result = item["model"], evaluation.get(item["model"], {})
        validation = item["validation"]
        metrics = {f"validation_{key}": float(value) for key, value in validation.items()}
        for arm, spread in item["effects"].items():
            metrics.update({f"validation_effect_arm{arm}_{key}": value for key, value in spread.items()})
        metrics.update({f"test_{key}": result.get(key) for key in
                        ("qini", "auuc", "rate_autoc", "factual_auc", "factual_log_loss", "pehe")})
        out[name] = {"params": {"release": record["release_id"], "seed": spec.seed,
                                "feature_version": spec.feature_version, "train_rows": record_models["train_users"],
                                "validation_rows": record_models["validation_users"], **item["settings"]},
                     "servable": True, "metrics": metrics}
    return out


def run_round(spec: RoundSpec, adapter: ExperimentAdapter, root: Path, release_id: str,
              first_at: pd.Timestamp, *, enable_mlflow: bool = False,
              prepared: etl.Prepared | None = None) -> Path:
    """Run one round. `prepared` is the ETL output when Airflow ran the ETL step as its own task."""
    first_at, first_read, online_at, final_read, next_at = round_dates(spec, first_at)
    parent = active_release(root, spec.experiment_id)
    plan = plan_path(spec)
    home = experiment_dir(spec.experiment_id)
    experiment_files = (plan, adapter_file(spec), home / "data" / "data_generation.md")
    with build_directory(root, spec.experiment_id, release_id) as (folder, data, destination):
        stages = {}
        record = {"release_id": release_id, "round_id": f"{spec.experiment_id}-{first_at.strftime('%Y%m%dT%H%M%SZ')}",
                  "experiment_id": spec.experiment_id, "name": spec.name, "simulation": spec.simulation,
                  "primary": spec.primary, "long_outcome": spec.long_outcome, "read_at": final_read.isoformat(),
                  "actions": [a.name for a in spec.actions], "stages": stages, "decision": "investigate"}
        from app.agents.explain_memory import lessons

        record["prior_lessons"] = lessons(root, spec.experiment_id, release_id)  # advisory; no gate reads it
        write_json(folder / "spec.json", spec.model_dump(mode="json"))
        (folder / "plan.yaml").write_bytes(plan.read_bytes())
        write_json(folder / "runtime.json", provenance(experiment_files))
        logger.info("Round %s release %s started; first assignment at %s.", spec.experiment_id, release_id,
                    first_at.isoformat())
        try:
            _execute(spec, adapter, folder, data, record, (first_at, first_read, online_at, final_read, next_at),
                     prepared)
        except RoundBlocked as exc:
            record["blocked_reason"] = str(exc)
            record["decision"] = "investigate"
            logger.warning("Round %s release %s blocked: %s", spec.experiment_id, release_id, exc)
        stages.setdefault("Record", {}).update(status="recorded", manifest="manifest.json", parent=parent,
                                               rollback=parent, results_folder=f"results/{release_id}",
                                               data_folder=f"data/{release_id}")
        offline = record.get("offline_policy", {})
        relative_profit = offline.get("profit_difference", {}).get("lower")
        gates = {"data_checks": "blocked_reason" not in record,
                 "offline_policy_evaluated": "offline_policy" in record,
                 "offline_profit_noninferiority": relative_profit is not None and relative_profit >= -spec.online.profit_margin,
                 "online_and_guardrail_evidence": record["decision"] == "advance",
                 "monitoring_healthy": record.get("monitoring", {}).get("status") == "pass"}
        record["release_gates"] = gates
        failed = [name for name, ok in gates.items() if not ok]
        (logger.warning if failed else logger.info)(
            "Round %s release %s decision=%s; failed gates: %s", spec.experiment_id, release_id,
            record["decision"], ", ".join(failed) or "none")
        write_json(folder / "round.json", record)
        _write_summary(folder, record)  # MLflow logs report.md with the model
        version = None
        if enable_mlflow and "evaluation" in record:
            try:
                version = _mlflow(spec, folder, record)
            except Exception as exc:  # Tracking is evidence, not a gate: record the failure and continue.
                logger.warning("MLflow logging failed: %s", exc)
                version = {"error": f"{type(exc).__name__}: {exc}"}
            record["mlflow"] = version
            write_json(folder / "round.json", record)
            _write_summary(folder, record)
        fields = release_fields(spec, record, parent, all(gates.values()), version, data)
        write_stage_reports(folder, data, record, spec.model_dump(mode="json"), fields)
        manifest = {**fields, "artifacts": {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()},
                    "data": {p.name: digest(p) for p in sorted(data.iterdir()) if p.is_file()}}
        write_json(folder / "manifest.json", manifest)
    verify(destination)
    from app.agents.explain_memory import remember

    remember(destination, root)
    return destination


def _write_summary(folder: Path, record: dict) -> None:
    """The round summary, report.md. Bytes, not text, so the hash does not depend on the OS line ending."""
    (folder / "report.md").write_bytes(markdown(record).encode("utf-8"))


def release_fields(spec: RoundSpec, record: dict, parent: str | None, gates_passed: bool, mlflow, data: Path) -> dict:
    """Every manifest field except the file hashes. The Record report shows them before the manifest exists."""
    return {"experiment_id": spec.experiment_id, "release_id": record["release_id"], "round_id": record["round_id"],
            "parent_release": parent, "rollback_release": parent, "simulation": spec.simulation,
            "decision": record["decision"], "gates_passed": gates_passed, "mlflow": mlflow,
            "plan_reference": "plan.yaml", "plan_version": spec.plan_version,
            "feature_version": spec.feature_version, "estimator": record.get("model_selection", {}).get("selected"),
            "policy_model": record.get("candidate_policy", {}).get("model"),
            "policy_reference": CANDIDATE_FILE if "candidate_policy" in record else None,
            "optimizer": "greedy value per reserved cost",
            "outcome_version": spec.plan_version,
            "training_snapshot": table_file("train") if (data / table_file("train")).is_file() else None,
            "evaluation_snapshot": table_file("test") if (data / table_file("test")).is_file() else None,
            "monitoring_reference": "round.json#monitoring" if "monitoring" in record else None,
            "report_format": REPORT_FORMAT}


def stored_files(folder: Path, data: Path, skip: tuple[str, ...]) -> list[dict]:
    """(file, kind, size, sha) of every result and data file, for the Record report's file list."""
    rows = []
    for kind, base in (("Result", folder), ("Data", data)):
        for path in sorted(base.iterdir()):
            if path.is_file() and not (kind == "Result" and (path.name in skip or path.name.startswith(skip))):
                rows.append({"file": path.name, "kind": kind, "size": path.stat().st_size, "sha": digest(path)})
    return rows


def write_stage_reports(folder: Path, data: Path, record: dict, spec: dict, fields: dict) -> None:
    """Write the stage reports (Markdown, figures, long tables). Record (step 10) comes last because it lists
    the hashes of every other file; it cannot list itself or manifest.json, which is written after it."""
    data_files = sorted(p.name for p in data.iterdir() if p.is_file())
    for name, content in build_stages(record, spec, fields, data_files).items():
        (folder / name).write_bytes(content)
    stored = stored_files(folder, data, (f"{RECORD_STEM}.", "manifest.json"))
    for name, content in build_record_stage(record, spec, fields, stored, data_files).items():
        (folder / name).write_bytes(content)


STAGE_FILE = re.compile(r"^\d\d_[a-z_]+\.")  # a stage report or one of its figures and tables


def rebuild_reports(root: Path, experiment: str, release: str) -> Path:
    """Rewrite the stage reports of a recorded release from its round.json, then its manifest.

    Only the stage report files and manifest.json change; round.json, report.md, the model, spec, plan,
    runtime and every data file keep their bytes. The new folder is built beside the release and swapped in
    by rename; the previous folder is kept as results/.old-<release> until it is no longer needed.
    """
    folder = release_folder(root, experiment, release)
    manifest = verify(folder)
    if active_release(root, experiment) == release or journaled(root, experiment, release):
        raise ValueError(f"Release {release} has been promoted or rolled back to; its evidence stays frozen.")
    data = data_folder(folder)
    record, spec = read_json(folder / "round.json"), read_json(folder / "spec.json")
    fields = {key: value for key, value in manifest.items() if key not in ("artifacts", "data")}
    fields["report_format"] = REPORT_FORMAT
    build, old = folder.parent / f".rebuild-{release}", folder.parent / f".old-{release}"
    if build.exists() or old.exists():
        raise FileExistsError(f"{build.name} or {old.name} exists from an earlier rebuild; check and remove it first.")
    build.mkdir()
    try:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.name != "manifest.json" and not STAGE_FILE.match(path.name):
                shutil.copy2(path, build / path.name)
        write_stage_reports(build, data, record, spec, fields)
        rebuilt = {**fields, "artifacts": {p.name: digest(p) for p in sorted(build.iterdir()) if p.is_file()},
                   "data": manifest["data"]}
        kept = {name for name in manifest["artifacts"] if not STAGE_FILE.match(name)}
        if any(rebuilt["artifacts"].get(name) != manifest["artifacts"][name] for name in kept):
            raise ValueError("A file other than a stage report changed during the rebuild.")
        write_json(build / "manifest.json", rebuilt)
    except BaseException:
        shutil.rmtree(build)
        raise
    folder.rename(old)
    build.rename(folder)
    try:
        verify(folder)
    except ValueError:
        folder.rename(build)
        old.rename(folder)
        raise
    return folder


def policy_version(release: str, candidate: CandidatePolicy, folder: Path) -> str:
    """<release>/<model>@<model hash>+<policy hash>: the first 12 characters of the SHA-256 of model.joblib and of
    candidate_policy.json. model.joblib holds every model, so the policy file's hash is needed to name the policy."""
    return (f"{release}/{candidate.model}@{digest(folder / 'model.joblib')[:12]}"
            f"+{digest(folder / CANDIDATE_FILE)[:12]}")


def _timer(record: dict, name: str, started: float) -> float:
    now = time.perf_counter()
    record.setdefault("timings", {})[name] = round(now - started, 2)
    return now


def _segment_guardrail(test: pd.DataFrame, models, candidate: np.ndarray, spec: RoundSpec) -> list[dict]:
    """Promotion gate 6: DR effect among users the candidate would target, in key segments."""
    from app.agents.estimate_selection import dr_effects

    pseudo = dr_effects(test, models.predict(test, "t_learner")[0])
    rows = []
    for name, labels in (("Lifecycle", test["lifecycle"]), ("Member", test["member"].map({0: "No", 1: "Yes"}))):
        for value in sorted(labels.unique()):
            index = np.flatnonzero((labels == value).to_numpy() & (candidate > 0))
            if len(index) < 30:
                rows.append({"segment": f"{name}: {value}", "targeted": int(len(index)), "effect": None})
                continue
            values = pseudo[index, candidate[index]]
            se = values.std(ddof=1) / np.sqrt(len(values))
            rows.append({"segment": f"{name}: {value}", "targeted": int(len(index)), "effect": float(values.mean()),
                         "lower": float(values.mean() - 1.96 * se), "upper": float(values.mean() + 1.96 * se)})
    return rows


def promotion_gates(record: dict, spec: RoundSpec) -> list[dict]:
    """The seven promotion conditions of uplift_system_notes section 4.1, read from the round evidence."""
    stages, evaluation = record["stages"], record.get("evaluation", {})
    # Gates 2 and 3 check the ranking and calibration of the model the candidate policy uses (stage 7's choice).
    # The policy orders users by net value per dollar, not by this ranking; the gates check the model's effect signs.
    policy_model = record.get("candidate_policy", {}).get("model") or record.get("model_selection", {}).get("selected")
    selected = evaluation.get("models", {}).get(policy_model, {})
    name = label(policy_model) if policy_model else "the policy model"
    offline = record.get("offline_policy", {})
    qini = selected.get("qini_ci")
    blp = selected.get("blp")
    binned = selected.get("calibration_test")
    calibration = selected.get("calibration") or []
    predicted = np.mean([b["predicted_effect"] for b in calibration]) if calibration else None
    measured = np.mean([b["estimated_effect"] for b in calibration]) if calibration else None
    spread = 1.96 * np.sqrt(sum(b["se"] ** 2 for b in calibration)) / len(calibration) if calibration else None
    slope_low, slope_high = ((blp["slope"] - 1.96 * blp["slope_se"], blp["slope"] + 1.96 * blp["slope_se"]) if blp
                             else (None, None))
    harm = [row for row in record.get("segment_guardrail", []) if row.get("upper") is not None
            and row["upper"] < -spec.online.harm_margin]
    profit, difference = offline.get("candidate_profit"), offline.get("profit_difference")
    rows = [
        ("1. Data diagnostics", stages.get("Data diagnose", {}).get("review", {}).get("verdict") == "proceed",
         "Diagnostics review says proceed"),
        ("2. Ranking", bool(qini) and qini["lower"] > 0,
         f"Qini of {name} (policy model) {qini['estimate']:+.5f}, 95% CI [{qini['lower']:+.5f}, {qini['upper']:+.5f}]"
         if qini else "Not evaluated"),
        # Calibrated: the slope's 95% interval excludes 0 (the scores rank) and contains 1 (their size is right).
        ("3. Calibration (slope and level)", bool(blp) and slope_low > 0 and slope_low <= 1 <= slope_high
         and predicted is not None and abs(predicted - measured) <= spread and bool(binned) and binned["p"] >= 0.05,
         (f"{name}: BLP slope {blp['slope']:.2f} [{slope_low:.2f}, {slope_high:.2f}]; mean predicted "
          f"{predicted * 100:+.2f} pp vs "
          f"measured {measured * 100:+.2f} pp (±{spread * 100:.2f}); per-bin χ² p = {binned['p']:.3f}")
         if blp and predicted is not None and binned else "Scores have no calibration slope"),
        ("4. Policy value", bool(profit) and profit["estimate"] > 0 and bool(difference) and difference["estimate"] > 0,
         f"Candidate profit vs no coupon {profit['estimate']:+.3f} $/user; vs incumbent {difference['estimate']:+.3f}"
         if profit and difference else "Not evaluated"),
        ("5. Value uncertainty", bool(difference) and difference["lower"] >= -spec.online.profit_margin,
         f"Lower 95% limit vs incumbent {difference['lower']:+.3f} $/user, margin −{spec.online.profit_margin}"
         if difference else "Not evaluated"),
        ("6. Segment guardrail", "segment_guardrail" in record and not harm,
         "No key segment below the harm margin" if not harm else "Harm in " + ", ".join(r["segment"] for r in harm)),
        ("7. Online validation", record.get("decision") == "advance", f"Online policy test decision: {record.get('decision')}"),
    ]
    return [{"gate": name, "passed": bool(ok), "evidence": evidence} for name, ok, evidence in rows]


def _execute(spec: RoundSpec, adapter: ExperimentAdapter, folder: Path, data: Path, record: dict, dates: tuple,
             prepared: etl.Prepared | None) -> None:
    """`folder` receives results (model, policy actions); `data` receives every data table."""
    from app.agents import (
        baseline_outcomes,
        diagnose,
        estimate_baseline,
        estimate_h2o,
        estimate_segments,
        monitor_checks,
        online_context,
        treatment_assignment,
        treatment_snapshot,
    )
    from app.agents.budget_optimize import budget_stage
    from app.agents.evaluate_value import policy_nuisance
    from app.agents.monitor import weekly_monitoring
    from app.agents.policy import policy_stage

    first_at, first_read, online_at, final_read, next_at = dates
    stages = record["stages"]
    clock = time.perf_counter()

    # 1 · ETL: generate (simulation) or load the snapshots, and check the point-in-time contract.
    prepared = prepared or etl.prepare(spec, adapter, first_at)
    initial, online = prepared.first, prepared.online
    contracts = {"first": etl.snapshot_report(initial, spec, first_at),
                 "online": etl.snapshot_report(online, spec, online_at)}
    failed = [name for name, report in contracts.items() if report["status"] != "pass"]
    stages["ETL"] = {"status": "investigate" if failed else "pass", **prepared.report, "contracts": contracts}
    if failed:
        raise RoundBlocked(f"Snapshot contract failed for {', '.join(failed)}. {json.dumps(contracts, default=str)}")
    save_frame(data, "first_snapshot", initial)
    save_frame(data, "online_snapshot", online)
    # Order history before the campaign, for the prediction baseline (4.1): its label week starts at
    # label_start(), and app activity is recorded there too. Only a simulator that back-fills history offers it.
    history = (adapter.history(initial, spec.seed, first_at, (estimate_baseline.label_start(spec, first_at),))
               if hasattr(adapter, "history") else None)
    if history is not None:
        for name, frame in history.items():
            save_frame(data, f"first_history_{name}", frame)
    clock = _timer(record, "ETL", clock)

    # 2 · Treatment: run the experiment (describe the eligible users, randomize, deliver) and collect results.
    snapshot = {**contracts["first"],
                **treatment_snapshot.describe_snapshot(initial, spec, first_at, prepared.screening),
                "file": table_file("first_snapshot")}
    stages["Treatment"] = {"status": "recorded", "snapshot": snapshot}
    if not np.isfinite(adapter.limits(initial)).all():
        raise RoundBlocked("The common-action experiment requires support for every action in its eligible population.")
    shares = {-1: spec.first_holdout_share, **{arm: action.probability * (1 - spec.first_holdout_share)
                                               for arm, action in enumerate(spec.actions)}}
    assigned = randomize(initial, shares, spec.seed + 2, first_at)
    if spec.treatment.assignment_field:
        assigned[spec.treatment.assignment_field] = assigned["group"]
    assigned["action"] = assigned["group"].clip(lower=0)
    trial = adapter.observe(initial, assigned.copy(), spec.seed + 3)
    save_trial(data, "first", trial)
    stages["Treatment"].update({"definition": spec.treatment.definition, "unit": spec.treatment.unit,
                           "assigned_time": first_at.isoformat(), "first_read": first_read.isoformat(),
                           "shares_eligible": shares, "campaign_window_h": spec.treatment_hours,
                           "primary_window_h": spec.primary_hours,
                           "long_window_h": spec.long_hours, "label_lag_h": spec.label_lag_hours,
                           "main_action_probabilities": {i: item.probability for i, item in enumerate(spec.actions)},
                           "design_power": design_power(int(min(shares[i] for i in range(len(spec.actions))) * len(initial)),
                                                        spec.planning_baseline, spec.planning_treatment_lift,
                                                        0.05 / (len(spec.actions) - 1))})
    diagnostics, joined = audit(initial, assigned, trial, shares, spec, first_read)
    stages["Data diagnose"] = diagnostics
    clock = _timer(record, "Treatment", clock)
    if not joined.empty:
        stages["Treatment"]["arm_table"] = treatment_assignment.arm_table(joined, spec, shares)
        _, shift = support(initial, online, spec.features)
        assignment = diagnose.assignment_check(joined, spec, spec.seed + 5)
        leakage = diagnose.leakage_check(joined, spec, first_at)
        diagnostics.update(assignment_prediction=assignment, leakage=leakage, shift=shift,
                           maturity=treatment_assignment.maturity_by_arm(joined))
        diagnostics["review"] = diagnose.diagnostics_review(diagnostics, snapshot, assignment,
                                                             leakage, shift, spec)
    if diagnostics["status"] != "pass":
        raise RoundBlocked(f"First experiment data audit returned {diagnostics['status']}.")
    if diagnostics["review"]["verdict"] != "proceed":
        diagnostics["status"] = "investigate"
        raise RoundBlocked(diagnostics["review"]["summary"])
    clock = _timer(record, "Data diagnose", clock)
    record["treatment"] = read_treatment(joined, spec)
    main = joined[joined["group"].ge(0)].copy()
    main["propensity"] = main["group"].map({i: item.probability for i, item in enumerate(spec.actions)})
    train, validation, test = split(main, spec.seed + 4)
    for name, frame in (("train", train), ("validation", validation), ("test", test)):
        save_frame(data, name, frame)
    try:
        models = fit_models(train, spec)
    except ValueError as exc:
        raise RoundBlocked(str(exc)) from exc
    h2o = estimate_h2o.fit_predict(train, {"validation": validation, "test": test}, spec)
    record["model_selection"] = select_model(models, validation)
    candidates = uplift_models(models, validation, record["model_selection"], [a.name for a in spec.actions],
                               spec.actions[1].probability, spec.seed, len(train))
    joblib.dump(models, folder / "model.joblib", compress=3)
    truth = adapter.truth(test) if spec.simulation else None
    if truth is not None:
        # The simulator's true expected outcome per test user and action, used for PEHE and calibration, and,
        # when the simulator plants a retention effect, the expected orders in the 30 days after the campaign.
        later = adapter.retention_truth(test) if hasattr(adapter, "retention_truth") else None
        save_frame(data, "test_truth", pd.DataFrame(
            {"user_id": test["user_id"].to_numpy(),
             **{f"true_{action.name}": truth[:, i] for i, action in enumerate(spec.actions)},
             **({f"true_later_orders_{action.name}": later[:, i] for i, action in enumerate(spec.actions)}
                if later is not None else {})}))
    baseline = {}
    if history is not None:
        # Prediction baseline: train the prediction model on the label week before the campaign, score everyone at
        # the campaign start, and estimate the three-tier strategy with a cross-fitted retention model.
        model_record, policy, table, scores = estimate_baseline.run(history, initial, joined,
                                                                    spec, first_at)
        save_frame(data, "baseline_training", table)
        save_frame(data, "baseline_scores", scores)
        baseline = {"prediction_baseline": model_record, "baseline_policy": policy}
    stages["Estimate"] = {
        "status": "pass", "splits": {"train": len(train), "validation": len(validation), "test": len(test)},
        "feature_order": list(spec.features),
        **baseline,
        "segments": estimate_segments.segment_uplift(main, spec),
        "uplift_models": candidates,
        "uplift_tree_rules": models.trees[spec.online.incumbent_action - 1].rules(),
        "h2o": {key: value for key, value in h2o.items() if key != "predictions"}}
    clock = _timer(record, "Estimate", clock)
    outside, heldout_support = support(train, test, spec.features)
    extra_test = {"h2o_uplift_forest": h2o["predictions"]["test"]} if h2o["status"] == "fitted" else None
    limits = adapter.limits(test)
    evaluation = model_scorecard(models, test, spec, truth, outside, extra_test)
    evaluation["seed_study"] = seed_study(models, train, test, spec, truth, outside, limits, evaluation)
    record["evaluation"] = evaluation
    stages["Evaluate"] = {"status": "pass", "support": heldout_support, **record["model_selection"]}
    clock = _timer(record, "Evaluate", clock)
    # 6 · Policy: fixed coverage, threshold and score policies on the N users (sample minus the long-term holdout).
    stages["Policy"], population, weights = policy_stage(
        main, train, test, models, spec, evaluation, adapter.limits,
        lambda frame: support(train, frame, spec.features)[0], int(joined["group"].eq(-1).sum()))
    clock = _timer(record, "Policy", clock)
    # 7 · Budget optimize: the value matrix of each model, solved for the full budget and for the top K users.
    stages["Budget optimize"] = budget_stage(population, stages["Policy"], test, models, spec, weights, limits, outside)
    # The candidate policy of the online test is stage 7's recommendation, frozen here as a share of each cohort.
    try:
        candidate = candidate_from_budget(stages["Budget optimize"], population, spec)
    except ValueError as exc:
        raise RoundBlocked(str(exc)) from exc
    write_json(folder / CANDIDATE_FILE, candidate.as_dict())
    record["candidate_policy"] = {**candidate.as_dict(), "file": CANDIDATE_FILE,
                                  "cap_users": candidate.cap(len(population.users)), "users": len(population.users)}
    # The frozen candidate and incumbent policies, on the held-out test users (offline value, promotion gates 4–6).
    candidate_actions, candidate_plan = policy_arrays(models, test, limits, spec, outside, candidate=candidate)
    incumbent, incumbent_plan = policy_arrays(models, test, limits, spec, outside, candidate=None, incumbent=True)
    record["offline_policy"] = evaluate_policy(test, candidate_actions, incumbent, spec, policy_nuisance(models, test))
    # Stage 7 chose on the value of this same rule on these users: the two must agree.
    chosen_plan = stages["Budget optimize"]["models"][candidate.model][candidate.strategy]
    if not np.isclose(chosen_plan["observed"]["net_value"]["estimate"],
                      record["offline_policy"]["candidate_profit"]["estimate"], rtol=0, atol=1e-9):
        raise RoundBlocked("Stage 7's value of the recommended plan differs from the frozen candidate's value.")
    record["segment_guardrail"] = _segment_guardrail(test, models, candidate_actions, spec)
    save_frame(folder, "heldout_policy_actions",
               pd.DataFrame({"user_id": test["user_id"], "candidate": candidate_actions, "incumbent": incumbent}))
    stages["Budget optimize"].update(candidate=candidate_plan, incumbent=incumbent_plan)
    clock = _timer(record, "Budget optimize", clock)

    if set(online["user_id"]) & set(initial["user_id"]):
        raise RoundBlocked("Policy test shares users with the first randomized treatment.")
    # Shadow scoring parity: the saved model and policy file must choose the same action for every online user.
    downloaded = load_model(folder / "model.joblib")
    frozen = CandidatePolicy.from_dict(read_json(folder / CANDIDATE_FILE))
    unsupported, _ = support(train, online, spec.features)
    online_limits = adapter.limits(online)
    live = policy_arrays(models, online, online_limits, spec, unsupported, candidate=candidate)[0]
    saved = policy_arrays(downloaded, online, online_limits, spec, unsupported, candidate=frozen)[0]
    if frozen != candidate or not np.array_equal(live, saved):
        raise RoundBlocked("Frozen model and candidate policy failed shadow scoring parity.")
    model_version = policy_version(record["release_id"], candidate, folder)
    online_trial, online_report = run_online(online, train, models, adapter, spec, online_at, final_read,
                                             model_version, candidate=candidate)
    save_trial(data, "online", online_trial)
    record.update(online=online_report, decision=online_report["decision"])
    if (data / table_file("baseline_scores")).is_file():
        # Stage 8, Tab 4: the stage 4 baseline strategy's value for every outcome index (predicted and observed in
        # the first experiment), against the candidate − holdout lifts of the online test.
        base = baseline_outcomes.baseline(data, spec)
        stages["Estimate"]["baseline_outcomes"] = base
        online_report["against_baseline"] = baseline_outcomes.against_online(data, spec, base)
    stages["Online test"] = {"status": online_report["decision"], "population": len(online),
                                    "shadow_scoring_parity": True,
                                    "assigned_time": online_at.isoformat(), "final_read": final_read.isoformat()}
    clock = _timer(record, "Online test", clock)

    exposure = online.merge(online_trial.deliveries[["user_id", "delivered", "delivered_time"]], on="user_id")
    # 10 · Record: the ETL step refreshes the snapshot with exposure history; run_round adds the manifest. It is
    # computed before Monitor, which reads the refreshed snapshot, but Monitor is stage 9 and is listed first.
    refreshed = etl.extract(adapter, "refresh", len(online), spec.seed + 115, next_at, exposure).sort_values("user_id")
    refresh = etl.check(refreshed, spec, next_at)
    stages["Record"] = {"refreshed_snapshot": refresh}
    save_frame(data, "refreshed_snapshot", refreshed)
    retained = int(refreshed["user_id"].isin(online["user_id"]).sum())
    recent = refreshed["prior_delivery_count"].gt(0) & refreshed["days_since_delivery"].le(7)
    _, refresh_shift = support(train, refreshed, spec.features)
    refresh.update(
        retained=retained, entering=len(refreshed) - retained, leaving=len(online) - retained,
        previous_read=final_read.isoformat(), cutoff=next_at.isoformat(), file=table_file("refreshed_snapshot"),
        treatment_history={"any_prior_delivery": float(refreshed["prior_delivery_count"].gt(0).mean()),
                           "delivered_last_7_days": float(recent.mean()),
                           "prior_delivery_counts": {str(k): int(v) for k, v in
                                                     refreshed["prior_delivery_count"].value_counts().sort_index().items()}},
        shift_vs_training={"outside_share": refresh_shift["outside_share"],
                           "max_psi": max(refresh_shift["feature_psi"].values())},
        summary=treatment_snapshot.describe_snapshot(refreshed, spec, next_at)["summary"])
    clock = _timer(record, "Record", clock)
    record["monitoring"] = monitor(train, refreshed, online_report, models, spec, candidate)
    record["monitoring"]["weekly"] = weekly_monitoring(train, models, adapter, spec, next_at + pd.Timedelta(days=7),
                                                       online_report["decision"] == "advance", data,
                                                       candidate=candidate, model_version=model_version)
    weekly = record["monitoring"]["weekly"]
    checks = monitor_checks.analyze(data, spec, models, candidate, pd.Timestamp(weekly["read_at"]))
    checks["alerts"] = monitor_checks.alert_log(checks, weekly, spec)
    record["monitoring"]["checks"] = checks
    # Stage 8, Tab 3: the context of the policy test period and the treatment history of its users.
    online_report["context"] = online_context.context(data, online_at, spec.treatment_hours)
    online_report["history"] = online_context.history(data, refreshed, online, checks["weeks"])
    if any(row["status"] == "alert" for row in checks["alerts"]):
        record["monitoring"]["status"] = "investigate"
    stages["Monitor"] = {"status": record["monitoring"]["status"]}
    stages["Record"] = stages.pop("Record")
    _timer(record, "Monitor", clock)
    record["promotion_gates"] = promotion_gates(record, spec)


def load_model(path: Path):
    return joblib.load(path)


def score_release(folder: Path, rows: list[dict], cutoff: pd.Timestamp) -> dict:
    if cutoff.tzinfo is None:
        raise ValueError("Scoring cutoff requires a timezone.")
    manifest = verify(folder, ("model.joblib", CANDIDATE_FILE, "spec.json", table_file("train")))
    spec = RoundSpec.model_validate(read_json(folder / "spec.json"))
    frame = pd.DataFrame(rows)
    for name in ("feature_time", "available_time"):
        if name in frame:
            frame[name] = pd.to_datetime(frame[name], utc=True, errors="coerce")
    etl.check(frame, spec, cutoff)
    frame = frame.sort_values("user_id").reset_index(drop=True)
    reference = read_frame(data_folder(folder) / table_file("train"), columns=list(spec.features))
    outside, drift = support(reference, frame, spec.features)
    model = load_model(folder / "model.joblib")
    candidate = CandidatePolicy.from_dict(read_json(folder / CANDIDATE_FILE))
    action, plan = policy_arrays(model, frame, adapter_for(spec).limits(frame), spec, outside, candidate=candidate)
    _, effects = model.predict(frame, candidate.model)
    return {"release": manifest["release_id"], "model": candidate.model, "strategy": candidate.strategy,
            "version": policy_version(manifest["release_id"], candidate, folder), "simulation": spec.simulation,
            "policy": plan, "support": drift,
            "rows": [{"user_id": user, "action": int(action[i]), "effect": float(effects[i, action[i]])}
                     for i, user in enumerate(frame["user_id"])]}
