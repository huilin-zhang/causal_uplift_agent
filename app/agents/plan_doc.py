"""Plan document · writes plan/plan.md from plan/plan.yaml.

plan.yaml is the only place a number is typed. This module renders it as Markdown for readers and for the
RAG index, so the document cannot disagree with what the pipeline runs. Do not edit plan.md by hand:
    python -m pipelines.run_pipeline render-plan <experiment>          write plan.md
    python -m pipelines.run_pipeline render-plan <experiment> --check  fail if plan.md is out of date
A test runs the check for every registered experiment.
"""

from __future__ import annotations

from pathlib import Path

from app.agents.contracts import RoundSpec


def _pct(value: float) -> str:
    return f"{value * 100:g}%"


def _table(header: tuple[str, ...], rows: list[tuple]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |" for row in rows]
    return out + [""]


def _value(spec: RoundSpec, path: str | None) -> str:
    if path is None:
        return "—"
    value = spec
    for part in path.split("."):
        value = value[part] if isinstance(value, dict) else getattr(value, part)
    return f"`{path}` = {value}"


def plan_markdown(spec: RoundSpec) -> str:
    online = spec.online
    policy_share = (1 - online.holdout_share - online.exploration_share) / 2
    main = 1 - spec.first_holdout_share
    out = [
        f"# {spec.name}: experiment plan", "",
        f"> Generated from `plan.yaml` by `python -m pipelines.run_pipeline render-plan {spec.experiment_id}`. "
        "Edit `plan.yaml`, not this file.", "",
        f"Experiment `{spec.experiment_id}` · plan version `{spec.plan_version}` · "
        f"{'simulated data' if spec.simulation else 'observed data'} (`{spec.adapter}`, seed {spec.seed})", "",
        "## 1. Question and decision", "",
        f"- **Question:** {spec.summary.question}",
        f"- **Hypothesis:** {spec.summary.hypothesis}",
        f"- **Decision rule:** {spec.summary.decision}", "",
        "## 2. Treatment and control", "",
        spec.treatment.definition, "",
        f"- **Unit:** {spec.treatment.unit}",
        f"- **Control:** {spec.treatment.control}", "",
        *_table(("Arm", "Share of the main experiment", "Share of eligible users"),
                [(a.name, _pct(a.probability), _pct(a.probability * main)) for a in spec.actions]),
        f"Long-term holdout: {_pct(spec.first_holdout_share)} of eligible users, set aside before the arms.", "",
        "## 3. Outcomes and windows", "",
        f"- **Primary outcome:** {spec.primary} (window {spec.primary_hours} hours)",
        f"- **Long-window outcome:** {spec.long_outcome} (window {spec.long_hours} hours)",
        f"- **Data lag before a read:** {spec.label_lag_hours} hours", "",
        "## 4. Metrics", "",
        *_table(("Metric", "Definition"), list(spec.metrics.items())),
        "## 5. Business targets", "",
        f"- **North Star:** {spec.targets.north_star.name}. {spec.targets.north_star.rule} "
        f"({_value(spec, spec.targets.north_star.setting)})", "",
        "### Business goals", "",
        *_table(("Goal", "Rule", "Checked with"),
                [(t.name, t.rule, _value(spec, t.setting)) for t in spec.targets.business_goals]),
        "### Guardrails", "",
        *_table(("Guardrail", "Rule", "Checked with"),
                [(t.name, t.rule, _value(spec, t.setting)) for t in spec.targets.guardrails]),
        "## 6. User features", "",
        f"Feature version `{spec.feature_version}`, frozen at the assignment cutoff: "
        + ", ".join(f"`{f}`" for f in spec.features) + ".", "",
        f"- **CUPED covariate:** `{spec.cuped}`",
        "- **Segments:** " + ", ".join(f"`{s}`" for s in spec.segments), "",
        "## 7. Sizes and design", "",
        *_table(("Setting", "Value"), [
            ("Users in the first experiment", f"{spec.first_users:,}"),
            ("Long-term holdout share", _pct(spec.first_holdout_share)),
            ("Planning base rate", _pct(spec.planning_baseline)),
            ("Planning lift (for power)", f"{spec.planning_treatment_lift * 100:g} pp"),
            ("Bootstrap replicates", spec.bootstrap_reps)]),
        "## 8. Policy and budget", "",
        *_table(("Setting", "Value"), [
            ("Coverage cap", _pct(spec.coverage)),
            ("Budget per user", f"${spec.budget_per_user:,.2f}"),
            ("Effect threshold for the threshold policy", f"{spec.effect_threshold * 100:g} pp"),
            ("Incumbent policy action", spec.actions[online.incumbent_action].name)]),
        "## 9. Data checks", "",
        *_table(("Check", "Limit"), [
            ("Sample ratio mismatch: stop if p is below", spec.srm_alpha),
            ("Largest standardized mean difference", spec.max_smd),
            ("Share of users outside training support", _pct(spec.max_ood)),
            ("Feature drift (PSI) per feature", spec.max_psi),
            ("Minimum users per arm and cell", spec.min_arm_n)]),
        "## 10. Online policy test", "",
        *_table(("Setting", "Value"), [
            ("Users", f"{online.users:,}"),
            ("Candidate / incumbent / holdout / exploration",
             f"{_pct(policy_share)} / {_pct(policy_share)} / {_pct(online.holdout_share)} / "
             f"{_pct(online.exploration_share)}"),
            ("Minimum primary-outcome lift to advance", f"{online.minimum_lift * 100:g} pp"),
            ("Primary-outcome harm margin", f"{online.harm_margin * 100:g} pp"),
            ("Long-window outcome margin", f"{online.long_margin:g} per user"),
            ("Net contribution margin", f"${online.profit_margin:,.2f} per user"),
            ("Maximum delivery failure", _pct(online.max_delivery_failure)),
            *((f"Maximum {name.replace('_', ' ')}", _pct(limit)) for name, limit in online.operating_limits.items())]),
        "## 11. Monitoring", "",
        f"{spec.monitoring_weeks} production weeks of {spec.weekly_users:,} new users each after the online test.",
    ]
    return "\n".join(out).rstrip() + "\n"


def write_plan_doc(spec: RoundSpec, root: Path | None = None, *, check: bool = False) -> bool:
    """Write plan.md next to plan.yaml. Returns True when the file changed (or, with check, would change)."""
    from app.agents.catalog import plan_doc_path

    path = plan_doc_path(spec, root)
    text = plan_markdown(spec)
    current = path.read_text(encoding="utf-8") if path.is_file() else None
    if current == text:
        return False
    if not check:
        path.write_text(text, encoding="utf-8", newline="\n")
    return True
