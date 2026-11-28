"""Record · immutable local artifacts, the release manifest, and transactional serving release pointers.

One release (one run of the pipeline) is split over two folders of its experiment:
    experiments/<experiment>/data/<release>/     generated or loaded data (snapshots, trial tables, splits),
                                                 one Parquet file per table
    experiments/<experiment>/results/<release>/  reports, model and manifest.json
The manifest in the results folder hashes the files of both folders. The results folder is published last,
so a release exists only once its manifest exists.
"""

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
DATA, RESULTS = "data", "results"


def checked(value: str) -> str:
    if not IDENTIFIER.fullmatch(value):
        raise ValueError("Invalid experiment or release identifier.")
    return value


def release_folder(root: Path, experiment: str, release: str) -> Path:
    """The results folder of a release; its manifest is the release's evidence."""
    return root / checked(experiment) / RESULTS / checked(release)


def data_folder(results: Path) -> Path:
    """The data folder that belongs to a release's results folder."""
    return results.parent.parent / DATA / results.name


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def provenance(experiment_files: tuple[Path, ...] = ()) -> dict:
    """Hashes of the code and experiment files a round ran with (plan.yaml, simulator, data notes)."""
    files = [ROOT / "requirements.txt", *sorted((ROOT / "app" / "agents").rglob("*.py"))]
    files += [ROOT / "app" / "causal" / name for name in ("learners.py", "metrics.py", "experiment.py")]
    files += [ROOT / "app" / "services" / "registry.py", ROOT / "pipelines" / "run_pipeline.py"]
    files += [path for path in experiment_files if path.is_file()]
    return {"implementation": {_shown(path): digest(path) for path in files},
            "python": platform.python_version(),
            "dependencies": {name: version(name) for name in
                             ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "lightgbm", "joblib", "pydantic",
                              "altair", "vl-convert-python")}}


def _shown(path: Path) -> str:
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def save_trial(folder: Path, prefix: str, trial) -> None:
    for name, frame in (("assignments", trial.assignments), ("delivery", trial.deliveries),
                        ("outcomes", trial.outcomes), *trial.tables.items()):
        save_frame(folder, f"{prefix}_{name}", frame)


def table_file(name: str) -> str:
    """File name of a saved table, e.g. table_file("train") == "train.parquet"."""
    return f"{name}.parquet"


def save_frame(folder: Path, name: str, frame: pd.DataFrame) -> None:
    """Write one table as Parquet. Parquet keeps dtypes (nullable integers, strings, time zones), and the
    same table written by the same library versions gives the same bytes, so manifest hashes are stable."""
    frame.to_parquet(folder / table_file(name), engine="pyarrow", compression="zstd", index=False)


# Timestamp columns used to end in "_at". They now end in "_time". Releases saved before the rename still have
# the old names; read_frame renames them so old and new releases load the same way.
LEGACY_TIME_COLUMNS = {f"{name}_at": f"{name}_time" for name in (
    "assigned", "feature", "available", "delivered", "primary_available", "long_available", "record_available",
    "retention_available", "post_campaign_available", "campaign_start", "campaign_end", "order_completed",
    "order_placed", "canceled", "refunded", "ticket_opened", "coupon_redeemed", "prep_started",
    "restaurant_accepted", "food_ready", "courier_pickup", "first_order")}


def modern_columns(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rename(columns=LEGACY_TIME_COLUMNS)


def read_frame(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    return modern_columns(pd.read_parquet(path, engine="pyarrow", columns=columns))


RUN_NAME = re.compile(r"^run(\d+)$")


def next_release(root: Path, experiment: str) -> str:
    """The next free run name of an experiment: run001, run002, ... Results and data folders both count."""
    base = root / checked(experiment)
    taken = [int(m.group(1)) for kind in (RESULTS, DATA) if (base / kind).is_dir()
             for p in (base / kind).iterdir() if (m := RUN_NAME.match(p.name))]
    return f"run{max(taken, default=0) + 1:03d}"


def list_releases(root: Path, experiment: str) -> list[Path]:
    """Results folders of an experiment, newest first. Data folders without results are ignored."""
    directory = root / checked(experiment) / RESULTS
    return sorted((p.parent for p in directory.glob("*/manifest.json") if IDENTIFIER.fullmatch(p.parent.name)),
                  key=lambda p: (-p.stat().st_mtime_ns, p.name))


def verify(folder: Path, names: tuple[str, ...] | None = None) -> dict:
    """Check a release's identity and file hashes. `folder` is its results folder; data files are checked
    in the matching data folder. `names` checks only those files (results or data)."""
    manifest = read_json(folder / "manifest.json")
    if (folder.name != manifest["release_id"] or folder.parent.name != RESULTS
            or folder.parent.parent.name != manifest["experiment_id"]):
        raise ValueError("Manifest identity differs from the release path.")
    results, data = manifest["artifacts"], manifest.get("data", {})
    if set(results) & set(data):
        raise ValueError("A file is listed both as data and as a result.")
    if data and not data_folder(folder).is_dir():
        raise ValueError(f"The data folder of release {folder.name} is missing.")
    for name in [*results, *data] if names is None else names:
        bad = "/" in name or "\\" in name or name in {".", ".."}
        path, expected = (data_folder(folder) / name, data[name]) if name in data else (folder / name, results.get(name))
        if bad or digest(path) != expected:
            raise ValueError(f"Invalid artifact: {name}")
    return manifest


@contextmanager
def build_directory(root: Path, experiment: str, release: str):
    """Yield (results_stage, data_stage, destination).

    Both folders are written inside one temporary folder and published by rename: data first, then
    results, which hold the manifest. If the results rename fails, the data is moved back, so no data
    folder is left without results.
    """
    destination = release_folder(root, experiment, release)
    data_destination = data_folder(destination)
    if destination.exists():
        raise FileExistsError(f"Release already exists: {release}")
    if data_destination.exists():
        raise FileExistsError(f"Data for release {release} exists without results (an interrupted run?): "
                              f"{data_destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    data_destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=destination.parent.parent) as temp:
        results_stage, data_stage = Path(temp) / RESULTS, Path(temp) / DATA
        results_stage.mkdir()
        data_stage.mkdir()
        yield results_stage, data_stage, destination
        data_stage.rename(data_destination)
        try:
            results_stage.rename(destination)
        except OSError:
            data_destination.rename(data_stage)
            raise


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


def journaled(root: Path, experiment: str, release: str) -> bool:
    """Whether a release was ever promoted or rolled back to (its manifest digest is then on record)."""
    checked(experiment)
    if not (root / "release_journal.db").is_file():
        return False
    with _journal(root) as conn:
        row = conn.execute("SELECT 1 FROM events WHERE experiment = ? AND release_id = ? LIMIT 1",
                           (experiment, checked(release))).fetchone()
    return row is not None


def change_release(root: Path, experiment: str, release: str, reviewer: str, *, rollback: bool = False) -> str:
    """Change a local serving pointer only when frozen evidence permits it."""
    if not reviewer.strip():
        raise ValueError("A reviewer is required.")
    selected = release_folder(root, experiment, release)
    manifest = verify(selected)
    with _journal(root) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT release_id FROM serving WHERE experiment=?", (experiment,)).fetchone()
        active = row[0] if row else None
        if rollback:
            if active != release or not manifest["rollback_release"]:
                raise ValueError("Rollback requires an active release with a verified rollback target.")
            release = manifest["rollback_release"]
            selected = release_folder(root, experiment, release)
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
