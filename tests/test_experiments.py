"""The experiments folder: registry, release folders and what the RAG plugin reads."""

from __future__ import annotations

import pytest

from app.agents.catalog import create_experiment, plan_path, registry
from app.agents.contracts import load_spec
from app.agents.plan_doc import write_plan_doc
from app.agents.record import build_directory, data_folder, list_releases, release_folder, write_json
from app.core.config import ROOT
from app.llm.rag import documents
from app.services.knowledge import KnowledgeBase

EXPERIMENT = "coupon_30d_retention"
PLAN = ROOT / "experiments" / EXPERIMENT / "plan" / "plan.yaml"


def copy_experiment(root, name=EXPERIMENT):
    (root / name / "plan").mkdir(parents=True)
    (root / name / "plan" / "plan.yaml").write_bytes(PLAN.read_bytes())
    return root / name


def layout(folder):
    """Files and folders of an experiment, without generated run folders and caches."""
    skip = ("__pycache__",)
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*")
            if not any(part in skip for part in p.relative_to(folder).parts)
            and not (p.relative_to(folder).parts[0] in ("data", "results") and len(p.relative_to(folder).parts) > 1
                     and p.relative_to(folder).parts[1] not in ("__init__.py", "simulator.py", "data_generation.md",
                                                                ".gitkeep"))}


def test_registered_plan_has_targets_treatment_and_metrics():
    spec = registry()[EXPERIMENT]
    assert plan_path(spec) == PLAN
    assert spec.targets.north_star.setting == "primary"
    assert {t.setting for t in spec.targets.guardrails} >= {"online.long_margin",
                                                           "online.operating_limits.checkout_error"}
    assert spec.treatment.unit == "user" and "Receive a 5" in spec.treatment.definition
    assert "order_rate" in spec.metrics


def test_plan_does_not_need_the_markdown_documents(tmp_path):
    copy_experiment(tmp_path)
    assert list(registry(tmp_path)) == [EXPERIMENT]
    assert not list((tmp_path / EXPERIMENT).rglob("*.md"))


def test_every_registered_plan_md_is_up_to_date():
    """plan.md is generated from plan.yaml. Run `python -m pipelines.run_pipeline render-plan` if this fails."""
    for spec in registry().values():
        assert not write_plan_doc(spec, check=True), f"plan.md of {spec.experiment_id} is out of date"


def test_plan_text_takes_its_numbers_from_the_settings(tmp_path):
    folder = copy_experiment(tmp_path)
    spec = load_spec(folder / "plan" / "plan.yaml")
    assert "valid for 7 days" in spec.treatment.definition
    assert spec.long_outcome.endswith("over 28 days")
    assert any(t.rule.endswith(">= +0.2 pp") for t in spec.targets.business_goals)
    text = (folder / "plan" / "plan.yaml").read_text(encoding="utf-8")
    (folder / "plan" / "plan.yaml").write_text(text.replace("minimum_lift: 0.002", "minimum_lift: 0.003"),
                                               encoding="utf-8")
    changed = load_spec(folder / "plan" / "plan.yaml")
    assert any(t.rule.endswith(">= +0.3 pp") for t in changed.targets.business_goals)
    assert write_plan_doc(changed, tmp_path, check=True)  # plan.md would change too
    (folder / "plan" / "plan.yaml").write_text(text.replace("{primary_hours}", "{no_such_hours}", 1),
                                               encoding="utf-8")
    with pytest.raises(ValueError, match="unknown setting"):
        load_spec(folder / "plan" / "plan.yaml")


def test_new_experiment_has_the_same_layout_as_the_coupon_experiment(tmp_path):
    import shutil

    shutil.copytree(ROOT / "experiments" / "_template", tmp_path / "_template")
    folder = create_experiment(tmp_path, "new_test_01", "New test")
    write_plan_doc(registry(tmp_path)["new_test_01"], tmp_path)
    template_layout = layout(folder)
    coupon_layout = layout(ROOT / "experiments" / EXPERIMENT)
    assert template_layout - {"plan/plan.md"} == coupon_layout - {
        "plan/coupon_30d_retention_01.md", "plan/coupon_30d_retention_top20_02.md",
    }
    assert "plan/plan.md" in template_layout
    assert {"plan/coupon_30d_retention_01.md", "plan/coupon_30d_retention_top20_02.md"} <= coupon_layout
    assert list(registry(tmp_path)) == ["new_test_01"]  # _template itself is not registered
    with pytest.raises(FileExistsError):
        create_experiment(tmp_path, "new_test_01", "Again")


def test_registry_rejects_a_folder_that_holds_another_experiment(tmp_path):
    copy_experiment(tmp_path, "renamed_folder")
    with pytest.raises(ValueError, match="holds the plan of"):
        registry(tmp_path)


def test_setup_rejects_a_target_with_an_unknown_setting(tmp_path):
    folder = copy_experiment(tmp_path)
    path = folder / "plan" / "plan.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("setting: online.long_margin",
                                                             "setting: online.no_such_value"), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown setting"):
        load_spec(path)


def test_failed_publish_leaves_no_data_without_results(tmp_path, monkeypatch):
    from pathlib import Path

    real_rename = Path.rename

    def fail_results(self, target):
        if Path(target).parent.name == "results":
            raise OSError("locked")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_results)
    with pytest.raises(OSError, match="locked"):
        with build_directory(tmp_path, EXPERIMENT, "r-001") as (results, data, _):
            (data / "first_snapshot.csv.gz").write_bytes(b"rows")
            write_json(results / "manifest.json", {})
    assert not data_folder(release_folder(tmp_path, EXPERIMENT, "r-001")).exists()
    assert not release_folder(tmp_path, EXPERIMENT, "r-001").exists()


def test_release_list_ignores_orphan_data_and_staging(tmp_path):
    (tmp_path / EXPERIMENT / "data" / "orphan-001").mkdir(parents=True)
    (tmp_path / EXPERIMENT / "data" / ".staging" / "w-001").mkdir(parents=True)
    done = release_folder(tmp_path, EXPERIMENT, "done-001")
    done.mkdir(parents=True)
    write_json(done / "manifest.json", {})
    assert list_releases(tmp_path, EXPERIMENT) == [done]
    with pytest.raises(FileExistsError, match="without results"):
        with build_directory(tmp_path, EXPERIMENT, "orphan-001"):
            pass


def test_rag_reads_the_plan_but_not_templates_staging_or_unverified_reports(tmp_path):
    folder = copy_experiment(tmp_path)
    write_plan_doc(load_spec(folder / "plan" / "plan.yaml"), tmp_path)
    policy_plan = "coupon_30d_retention_top20_02.md"
    (folder / "plan" / policy_plan).write_bytes((PLAN.parent / policy_plan).read_bytes())
    (tmp_path / "_template").mkdir()
    (tmp_path / "_template" / "01_experiment_plan.md").write_text("## Placeholder\n[fill in]\n", encoding="utf-8")
    staging = folder / "data" / ".staging" / "w-001"
    staging.mkdir(parents=True)
    (staging / "notes.md").write_text("## Staged\ntext\n", encoding="utf-8")
    unverified = release_folder(tmp_path, EXPERIMENT, "fake-001")
    unverified.mkdir(parents=True)
    (unverified / "01_etl.md").write_text("## ETL\nnot in any manifest\n", encoding="utf-8")
    sources = [source for source, _, _ in documents([tmp_path], (), 3)]
    assert any(s.endswith(f"{EXPERIMENT}/plan/coupon_30d_retention_01.md") for s in sources)
    assert any(s.endswith(f"{EXPERIMENT}/plan/coupon_30d_retention_top20_02.md") for s in sources)
    assert not any(s.endswith(".yaml") for s in sources)  # plan.md carries the same content
    assert not any("_template" in s or ".staging" in s or "fake-001" in s for s in sources)
    kb = KnowledgeBase(documents=documents([tmp_path], (), 3))
    sections = {section for _, section, _ in kb.chunks}
    assert {"3. Index", "4. User Feature"} <= sections
    assert "5. Business targets" not in sections
