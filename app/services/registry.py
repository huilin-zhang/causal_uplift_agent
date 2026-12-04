"""MLflow tracking and registration for the rounds of the current pipeline.

Each round logs one parent run, one nested run per uplift candidate, and registers the selected model as a
new version. Which release is live is decided by the release files (promote / rollback in
pipelines.run_pipeline), not by MLflow aliases.
Code guide: section "MLflow registry" (sec:registry).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import ROOT

logger = logging.getLogger(__name__)


def _tracking_uri(uri: str) -> str:
    """Resolve a relative sqlite path against the project root, not the working dir."""
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not Path(uri[len(prefix):]).is_absolute():
        return prefix + (ROOT / uri[len(prefix):]).as_posix()
    return uri


def _client(cfg: dict):
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = _tracking_uri(cfg["mlflow"]["tracking_uri"])
    Path(uri.replace("sqlite:///", "")).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    return mlflow, MlflowClient(tracking_uri=uri)


def log_round(cfg: dict, round_params: dict[str, Any], candidates: dict[str, dict[str, Any]], selected: str,
              model_path: Path, artifacts: list[Path], scorer_files: list[Path] = ()) -> dict[str, Any]:
    """One parent run per round and one nested run per uplift candidate; register only the selected model.

    `scorer_files` (such as the frozen candidate_policy.json) are logged beside the model under scorer/, so the
    registered version holds what the scorer needs. Candidate metrics carry a `stage` tag: validation metrics drove selection, test metrics are reported after it.
    """
    mlflow, client = _client(cfg)
    name, exp_name = cfg["mlflow"]["model_name"], cfg["mlflow"]["experiment"]
    if client.get_experiment_by_name(exp_name) is None:
        artifact_root = Path(cfg["paths"]["artifacts"]) / "mlartifacts"
        client.create_experiment(exp_name, artifact_location=artifact_root.resolve().as_uri())
    experiment = mlflow.set_experiment(exp_name)
    runs = {}
    with mlflow.start_run(run_name=round_params["release"]) as parent:
        mlflow.log_params(round_params)
        mlflow.set_tags({"kind": "round", "selected_learner": selected})
        for learner, info in candidates.items():
            with mlflow.start_run(run_name=learner, nested=True) as child:
                mlflow.log_params({"learner": learner, **info.get("params", {})})
                mlflow.log_metrics({key: float(value) for key, value in info.get("metrics", {}).items()
                                    if value is not None and np.isfinite(value)})
                mlflow.set_tags({"kind": "candidate", "selected": str(learner == selected).lower(),
                                 "servable": str(info.get("servable", True)).lower()})
                runs[learner] = child.info.run_id
        mlflow.log_artifact(str(model_path), artifact_path="scorer")
        for path in scorer_files:
            mlflow.log_artifact(str(path), artifact_path="scorer")
        for path in artifacts:
            if path.is_file():
                mlflow.log_artifact(str(path), artifact_path="reports")
    version = client.create_model_version(name=_ensure_model(client, name), source=f"runs:/{parent.info.run_id}/scorer",
                                          run_id=parent.info.run_id, tags={"learner": selected,
                                                                           "release": round_params["release"],
                                                                           "policy_model": str(round_params.get("policy_model"))}).version
    return {"tracking_uri": _tracking_uri(cfg["mlflow"]["tracking_uri"]), "experiment": exp_name,
            "experiment_id": experiment.experiment_id, "parent_run_id": parent.info.run_id, "candidate_runs": runs,
            "model_name": name, "version": str(version), "selected": selected}


def round_runs(cfg: dict, limit: int = 50) -> list[dict[str, Any]]:
    """Recent candidate runs for the UI, newest first. Empty when MLflow is unavailable."""
    try:
        mlflow, client = _client(cfg)
        experiment = client.get_experiment_by_name(cfg["mlflow"]["experiment"])
        if experiment is None:
            return []
        found = client.search_runs([experiment.experiment_id], "tags.kind = 'candidate'",
                                   order_by=["attributes.start_time DESC"], max_results=limit)
    except Exception as exc:
        logger.warning("Could not read MLflow runs: %s", exc)
        return []
    return [{"run_id": run.info.run_id, "learner": run.data.params.get("learner"),
             "release": run.data.params.get("release"), "selected": run.data.tags.get("selected"),
             "start": run.info.start_time, **run.data.metrics} for run in found]


def _ensure_model(client, name: str) -> str:
    try:
        client.get_registered_model(name)
    except Exception:
        client.create_registered_model(name)
    return name
