"""Registered experiments and where their files live. Light imports, so the web app starts fast.

Each experiment is one folder under experiments/ (see experiments/README.md):
    experiments/<experiment_id>/plan/plan.yaml    the plan the pipeline runs (its only input file)
    experiments/<experiment_id>/plan/plan.md      generated from plan.yaml for readers (render-plan)
    experiments/<experiment_id>/data/<release>/    data generated or loaded for one run
    experiments/<experiment_id>/results/<release>/ reports and evidence of one run
A folder without plan/plan.yaml (for example a plan still being written as a document) is not registered.
"""

from __future__ import annotations

import importlib
from pathlib import Path

from app.agents.contracts import ExperimentAdapter, RoundSpec, load_spec
from app.core.config import get_settings

PLAN_DIR, PLAN, PLAN_DOC = "plan", "plan.yaml", "plan.md"


def experiments_root() -> Path:
    """Folder that holds every experiment, plus the release journal and round memory databases."""
    return Path(get_settings()["paths"]["experiments"])


def experiment_dir(experiment_id: str, root: Path | None = None) -> Path:
    return (root or experiments_root()) / experiment_id


def plan_path(spec: RoundSpec, root: Path | None = None) -> Path:
    return experiment_dir(spec.experiment_id, root) / PLAN_DIR / PLAN


def plan_doc_path(spec: RoundSpec, root: Path | None = None) -> Path:
    """The Markdown version of the plan, generated from plan.yaml."""
    filename = "coupon_30d_retention_01.md" if spec.experiment_id == "coupon_30d_retention" else PLAN_DOC
    return experiment_dir(spec.experiment_id, root) / PLAN_DIR / filename


def plan_name(spec: RoundSpec) -> str:
    """The plan's name, such as coupon_30d_retention_01: the plan document's filename, or the experiment ID."""
    stem = Path(plan_doc_path(spec).name).stem
    return stem if stem != Path(PLAN_DOC).stem else spec.experiment_id


def registry(root: Path | None = None) -> dict[str, RoundSpec]:
    result = {}
    for path in sorted((root or experiments_root()).glob(f"*/{PLAN_DIR}/{PLAN}")):
        if path.parent.parent.name.startswith(("_", ".")):  # _template is not an experiment
            continue
        spec = load_spec(path)
        folder = path.parent.parent.name
        if folder != spec.experiment_id:
            raise ValueError(f"Experiment folder {folder} holds the plan of {spec.experiment_id}.")
        result[spec.experiment_id] = spec
    return result


def adapter_for(spec: RoundSpec) -> ExperimentAdapter:
    """Create the experiment's data source named by `adapter` (module:Class) in its plan.yaml."""
    module, factory = spec.adapter.split(":", 1)
    return getattr(importlib.import_module(module), factory)(spec)


def adapter_file(spec: RoundSpec) -> Path:
    """Source file of the adapter module, recorded in each round's provenance."""
    return Path(importlib.import_module(spec.adapter.split(":", 1)[0]).__file__)


TEMPLATE = "_template"


def create_experiment(root: Path, experiment_id: str, name: str) -> Path:
    """Copy experiments/_template to experiments/<experiment_id>, so every experiment has the same layout:
    plan/plan.yaml, plan/plan.md, data/ (simulator.py, data_generation.md) and results/."""
    import re
    import shutil

    if not re.fullmatch(r"[a-z][a-z0-9_]+", experiment_id):
        raise ValueError("Use lowercase letters, digits and underscores, starting with a letter.")
    source, target = root / TEMPLATE, root / experiment_id
    if target.exists():
        raise FileExistsError(f"Experiment folder already exists: {target}")
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "README.md"))
    for path in target.rglob("*"):
        if path.is_file() and path.suffix in {".yaml", ".md", ".py"}:
            text = path.read_text(encoding="utf-8")
            path.write_text(text.replace("{{experiment_id}}", experiment_id).replace("{{name}}", name),
                            encoding="utf-8", newline="\n")
    return target
