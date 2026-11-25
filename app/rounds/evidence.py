"""Immutable local artifacts and transactional serving release pointers."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from app.core.config import ROOT

IDENTIFIER = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}$")


def checked(value: str) -> str:
    if not IDENTIFIER.fullmatch(value):
        raise ValueError("Invalid experiment or release identifier.")
    return value


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def provenance() -> dict:
    files = [ROOT / "requirements.txt", *sorted((ROOT / "app" / "rounds").rglob("*.py"))]
    files += [ROOT / "app" / "causal" / name for name in ("learners.py", "metrics.py", "experiment.py")]
    files += [ROOT / "app" / "services" / "registry.py", ROOT / "pipelines" / "run_round.py"]
    return {"implementation": {path.relative_to(ROOT).as_posix(): digest(path) for path in files},
            "python": platform.python_version(),
            "dependencies": {name: version(name) for name in
                             ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "joblib", "pydantic")}}


def save_trial(folder: Path, prefix: str, trial) -> None:
    for name, frame in (("assignments", trial.assignments), ("delivery", trial.deliveries),
                        ("outcomes", trial.outcomes)):
        export = frame.copy()
        export.to_csv(folder / f"{prefix}_{name}.csv.gz", index=False,
                      compression={"method": "gzip", "mtime": 0})


def save_frame(folder: Path, name: str, frame: pd.DataFrame) -> None:
    frame.to_csv(folder / f"{name}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


def list_releases(root: Path, experiment: str) -> list[Path]:
    directory = root / checked(experiment)
    return sorted((p.parent for p in directory.glob("*/manifest.json") if IDENTIFIER.fullmatch(p.parent.name)),
                  key=lambda p: (-p.stat().st_mtime_ns, p.name))


def verify(folder: Path, names: tuple[str, ...] | None = None) -> dict:
    manifest = read_json(folder / "manifest.json")
    if folder.name != manifest["release_id"] or folder.parent.name != manifest["experiment_id"]:
        raise ValueError("Manifest identity differs from the release path.")
    hashes = manifest["artifacts"]
    for name in hashes if names is None else names:
        if "/" in name or "\\" in name or name in {".", ".."} or digest(folder / name) != hashes.get(name):
            raise ValueError(f"Invalid artifact: {name}")
    return manifest


@contextmanager
def build_directory(root: Path, experiment: str, release: str):
    destination = root / checked(experiment) / checked(release)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Release already exists: {destination.name}")
    # Publish the directory in one rename after all files are written.
    with TemporaryDirectory(prefix=".building-", dir=destination.parent) as temp:
        stage = Path(temp) / "round"
        stage.mkdir()
        yield stage, destination
        stage.rename(destination)


def _journal(root: Path) -> sqlite3.Connection:
    root.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(root / "release_journal.db", timeout=30)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS serving (experiment TEXT PRIMARY KEY, release_id TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, experiment TEXT NOT NULL,
            release_id TEXT NOT NULL, operation TEXT NOT NULL, reviewer TEXT NOT NULL,
            at TEXT NOT NULL, manifest_digest TEXT NOT NULL);
    """)
    return conn


def active_release(root: Path, experiment: str) -> str | None:
    checked(experiment)
    if not (root / "release_journal.db").is_file():
        return None
    with _journal(root) as conn:
        row = conn.execute("SELECT release_id FROM serving WHERE experiment = ?", (experiment,)).fetchone()
    return row[0] if row else None


def change_release(root: Path, experiment: str, release: str, reviewer: str, *, rollback: bool = False) -> str:
    """Change a local serving pointer only when frozen evidence permits it."""
    if not reviewer.strip():
        raise ValueError("A reviewer is required.")
    directory = root / checked(experiment)
    selected = directory / checked(release)
    manifest = verify(selected)
    with _journal(root) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT release_id FROM serving WHERE experiment=?", (experiment,)).fetchone()
        active = row[0] if row else None
        if rollback:
            if active != release or not manifest["rollback_release"]:
                raise ValueError("Rollback requires an active release with a verified rollback target.")
            release = manifest["rollback_release"]
            selected = directory / checked(release)
            verify(selected)
        elif (manifest["simulation"] or manifest["parent_release"] != active
              or manifest["decision"] != "advance" or not manifest["gates_passed"]):
            raise ValueError("Promotion requires advancing live evidence, passing gates and current parent lineage.")
        conn.execute("INSERT INTO serving VALUES (?, ?) ON CONFLICT(experiment) DO UPDATE SET release_id=excluded.release_id",
                     (experiment, release))
        conn.execute("INSERT INTO events(experiment, release_id, operation, reviewer, at, manifest_digest) "
                     "VALUES (?, ?, ?, ?, ?, ?)",
                     (experiment, release, "rollback" if rollback else "promote", reviewer.strip(),
                      datetime.now(UTC).isoformat(), digest(selected / "manifest.json")))
    return release
