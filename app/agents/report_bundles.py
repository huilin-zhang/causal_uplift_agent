"""Zip downloads of the Record page (stage 10): groups of release files, built on the page when clicked.

A bundle is named in the Markdown like any download, `[label](stage_reports.zip)`. Its members come from the
manifest (artifacts = results folder, data = data folder), so every member is hashed and checked.
"""

from __future__ import annotations

import io
import re
import zipfile

# name -> (folder, file-name pattern, what it holds)
BUNDLES = {
    "stage_reports.zip": ("artifacts", re.compile(r"^\d\d_[a-z_]+\.md$"), "Stage reports"),
    "first_experiment_data.zip": ("data", re.compile(r"^first_.+\.parquet$"), "First experiment data"),
    "model_splits.zip": ("data", re.compile(r"^(train|validation|test|test_truth)\.parquet$"), "Model splits"),
    "policy_test_data.zip": ("data", re.compile(r"^online_.+\.parquet$"), "Policy test data"),
    "monitoring_weeks.zip": ("data", re.compile(r"^week\d+_.+\.parquet$"), "Monitoring weeks"),
}


def members(bundle: str, artifacts, data) -> list[str]:
    """File names of a bundle, sorted, from the results-folder and data-folder names given."""
    folder, pattern, _ = BUNDLES[bundle]
    names = artifacts if folder == "artifacts" else data
    return sorted(name for name in names if pattern.match(name))


def zip_bytes(files: list[tuple[str, bytes]]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files:
            archive.writestr(name, content)
    return out.getvalue()
