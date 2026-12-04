"""Explain · read-only evidence tools used by the Explain graph (app/agents/explain_graph.py).

Each tool takes IDs that the scope resolver has already checked, reads verified files only, and returns
`Evidence`: a short text, a citation to a file and field (or section), the fields it supplies, and the values
the renderer may print. No tool writes anything, trains, allocates budget or changes a release.

    read_round           facts from a run's round.json and manifest.json (decision, effects, release gates...)
    read_report_section  sections of one stage report of a run, checked against the manifest
    read_plan            sections of a plan document, or a run's frozen plan.yaml for an earlier version
    search_knowledge     cited passages from the context plugins (RAG), filtered to the scope
    read_history         facts of earlier verified runs from the round memory
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from app.agents.catalog import PLAN_DIR, plan_doc_path, registry
from app.agents.explain_memory import history, round_facts
from app.agents.record import read_json, release_folder, verify
from app.llm.plugins import RetrievalScope


@dataclass(frozen=True)
class Evidence:
    id: str
    text: str
    citation: str
    kind: str                                      # round, report, plan, knowledge, history, background, summary
    fields: tuple[str, ...] = ()                   # the required fields this evidence supplies
    scope: tuple[str, ...] = ()                    # (experiment, run or plan) it belongs to
    values: dict[str, str] = field(default_factory=dict, compare=False, hash=False)


STAGE_FILES = {"ETL": "01_etl.md", "Treatment": "02_treatment.md", "Data diagnose": "03_data_diagnose.md",
               "Estimate": "04_estimate.md", "Evaluate": "05_evaluate.md", "Policy": "06_policy.md",
               "Budget optimize": "07_budget_optimize.md", "Online test": "08_online_test.md",
               "Monitor": "09_monitor.md", "Record": "10_record.md"}
STAGE_NUMBER = {name: index for index, name in enumerate(STAGE_FILES, 1)}
GATE_NAMES = {
    "data_checks": "data checks", "offline_policy_evaluated": "offline policy evaluation",
    "offline_profit_noninferiority": "offline profit noninferiority check",
    "online_and_guardrail_evidence": "online and guardrail evidence", "monitoring_healthy": "healthy monitoring",
}
GATE_NAMES_ZH = {
    "data_checks": "数据检查", "offline_policy_evaluated": "离线策略评估",
    "offline_profit_noninferiority": "离线利润非劣检验", "online_and_guardrail_evidence": "线上与护栏指标证据",
    "monitoring_healthy": "监控正常",
}


def _pp(value: float) -> str:
    return f"{value * 100:+.2f}"


def read_round(root: Path, experiment: str, release: str) -> list[Evidence]:
    """Facts of one verified run. Effects of rate outcomes are printed in percentage points."""
    folder = release_folder(root, experiment, release)
    manifest = verify(folder, ("round.json",))
    record = read_json(folder / "round.json")
    base = f"{experiment}/results/{release}/round.json"
    key = (experiment, release)
    simulated = bool(record.get("simulation"))
    evidence_type = "simulation" if simulated else "observed"
    customers = "simulated customers" if simulated else "observed customers"
    out = [Evidence("primary", f"Primary outcome: {record['primary']}. Evidence type: {evidence_type} ({customers}).",
                    base + "#primary", "round", ("primary_definition", "evidence_type"), key,
                    {"evidence_type": evidence_type,
                     "text_zh": f"主指标定义：{record['primary']}。证据类型：{'模拟用户' if simulated else '真实观测'}。"}),
           Evidence("decision", f"Online decision: {record['decision']}. Evidence type: {evidence_type}.",
                    base + "#decision", "round", ("decision",), key,
                    {"decision": record["decision"], "text_zh": f"线上决策：`{record['decision']}`（{'模拟' if simulated else '实测'}）。"})]
    outcome = record.get("online", {}).get("effects", {}).get("outcome")
    if outcome:
        effect, lower, upper = (_pp(outcome[k]) for k in ("effect", "lower", "upper"))
        confidence = round(100 * outcome.get("confidence", 0.95))
        label = "simulated " if simulated else ""
        text = (f"Online policy test, {label}primary outcome rate, candidate minus incumbent policy: "
                f"{effect} percentage points ({confidence}% CI {lower} to {upper}), n = {outcome.get('n', 0):,}.")
        text_zh = (f"线上策略测试{'（模拟）' if simulated else ''}的主指标比率，候选策略减现有策略：{effect} 个百分点"
                   f"（{confidence}% 置信区间 {lower} 至 {upper}），n = {outcome.get('n', 0):,}。")
        out.append(Evidence("online-outcome", text, base + "#online/effects/outcome", "round",
                            ("primary_effect",), key,
                            {"primary_effect": f"{effect} percentage points ({confidence}% CI {lower} to {upper})",
                             "text_zh": text_zh}))
    gates = record.get("release_gates")
    if isinstance(gates, dict) and gates:
        failed = [GATE_NAMES.get(name, name.replace("_", " ")) for name, ok in gates.items() if not ok]
        passed = [GATE_NAMES.get(name, name.replace("_", " ")) for name, ok in gates.items() if ok]
        text = (f"Release gates passed: {', '.join(passed) or 'none'}. "
                f"Release gates failed: {', '.join(failed) or 'none'}.")
        failed_zh = [GATE_NAMES_ZH.get(name, name) for name, ok in gates.items() if not ok]
        passed_zh = [GATE_NAMES_ZH.get(name, name) for name, ok in gates.items() if ok]
        text_zh = f"发布条件中未通过：{'、'.join(failed_zh) or '无'}；已通过：{'、'.join(passed_zh) or '无'}。"
        out.append(Evidence("release-gates", text, base + "#release_gates", "round", ("release_gates",), key,
                            {"failed_gates": ", ".join(failed) or "none", "text_zh": text_zh}))
    if "gates_passed" in manifest:
        verdict = "passed" if manifest["gates_passed"] else "did not pass"
        verdict_zh = "通过了" if manifest["gates_passed"] else "没有通过"
        out.append(Evidence("gates-passed", f"Release manifest: the run {verdict} the release gates "
                            f"(gates_passed = {str(manifest['gates_passed']).lower()}).",
                            f"{experiment}/results/{release}/manifest.json#gates_passed", "round",
                            ("gates_passed",), key,
                            {"gates_passed": str(manifest["gates_passed"]).lower(),
                             "text_zh": f"发布清单记录：本轮{verdict_zh}发布条件"
                                        f"（gates_passed = {str(manifest['gates_passed']).lower()}）。"}))
    for fact in round_facts(record):
        if fact.id in {"decision", "online-outcome"}:
            continue
        fields = {"monitor": ("monitoring",), "model": ("model",), "blocked": ("blocked_reason",)}.get(fact.id, ())
        out.append(Evidence(fact.id, fact.text, fact.citation, "round", fields, key))
    return out


def _sections(text: str) -> list[tuple[str, str]]:
    """("## " or "### " heading, body) pieces of a Markdown report."""
    pieces, title, lines = [], "Introduction", []
    for line in text.splitlines():
        match = re.match(r"^#{2,3}\s+(.+)$", line)
        if match:
            if "\n".join(lines).strip():
                pieces.append((title, "\n".join(lines).strip()))
            title, lines = match.group(1).strip(), []
        elif not line.startswith("# "):
            lines.append(line)
    if "\n".join(lines).strip():
        pieces.append((title, "\n".join(lines).strip()))
    return pieces


def _best(sections: list[tuple[str, str]], query: str, n: int) -> list[tuple[str, str]]:
    words = set(re.findall(r"[a-z]{3,}", query.casefold()))

    def score(item: tuple[str, str]) -> float:
        title, body = item
        found = set(re.findall(r"[a-z]{3,}", f"{title} {title} {body}".casefold()))
        return len(words & found) / (1 + len(body) / 4000)

    order = sorted(range(len(sections)), key=lambda i: (-score(sections[i]), i))
    keep = sorted(order[:n])  # the first section (what the stage checks) comes first when it is chosen
    return [sections[i] for i in keep]


def _excerpt(body: str, limit: int = 700, formulas: bool = True) -> str:
    text = body if formulas else re.sub(r"\$\$.*?\$\$", "(formula in the plan)", body, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def read_report_section(root: Path, experiment: str, release: str, stage: str, query: str,
                        n: int = 2) -> list[Evidence]:
    """The `n` sections of a stage report that best match the question, plus its overview section."""
    folder = release_folder(root, experiment, release)
    name = STAGE_FILES[stage]
    verify(folder, (name,))
    sections = _sections((folder / name).read_text(encoding="utf-8"))
    chosen = _best(sections, query, n)
    if sections and sections[0] not in chosen:
        chosen = [sections[0], *chosen[:n - 1]]
    source = f"experiments/{experiment}/results/{release}/{name}"
    return [Evidence(f"report-{STAGE_NUMBER[stage]}-{i}", _excerpt(body), f"{source} > {title}", "report",
                     (f"report:{stage}",), (experiment, release), {"stage": stage})
            for i, (title, body) in enumerate(chosen)]


PLAN_TOPICS = r"question|treatment|control|index|metric|arm|decision|design|size|policy|budget|monitor"


def read_plan(root: Path, experiment: str, plan_id: str | None, query: str, release: str | None = None,
              n: int = 4) -> list[Evidence]:
    """Sections of the plan document. With `release`, the plan.yaml frozen in that run (an earlier version)."""
    if release:
        folder = release_folder(root, experiment, release)
        verify(folder, ("plan.yaml",))
        from app.services.knowledge import split_yaml

        sections = split_yaml(folder / "plan.yaml")
        source = f"experiments/{experiment}/results/{release}/plan.yaml"
        key = (experiment, release)
    else:
        specs = registry(root)
        path = None
        if plan_id:
            candidate = root / experiment / PLAN_DIR / f"{plan_id}.md"
            path = candidate if candidate.is_file() else None
        if path is None and experiment in specs:
            path = plan_doc_path(specs[experiment], root)
        if path is None or not path.is_file():
            return []
        sections = _sections(path.read_text(encoding="utf-8"))
        source = f"experiments/{experiment}/{PLAN_DIR}/{path.name}"
        key = (experiment, path.stem)
    # A "what is the plan" question gets the core sections; a narrower one gets the best matches.
    broad = len(re.findall(r"[a-z]{3,}", query.casefold())) <= 6
    if broad:
        chosen = [s for s in sections if re.search(PLAN_TOPICS, s[0], re.IGNORECASE)][:n] or sections[:n]
    else:
        chosen = _best(sections, query, n)
    return [Evidence(f"plan-{i}", _excerpt(body, 600 if broad else 900, formulas=not broad), f"{source} > {title}",
                     "plan", ("plan",), key,
                     {"plan_id": key[1]}) for i, (title, body) in enumerate(chosen)]


def search_knowledge(plugins, query: str, scope: RetrievalScope, k: int = 4) -> list[Evidence]:
    """Cited passages inside the scope. Passages from plugins without scope support are background only."""
    out = []
    passages = plugins.retrieve_scoped(query, k, scope)
    best = max((p.score for p in passages), default=0.0)
    passages = [p for p in passages if p.score >= 0.4 * best]  # drop weak matches far below the best one
    for i, passage in enumerate(passages):
        meta = passage.metadata
        kind = "background" if meta.get("scope") == "unscoped" else {
            "report": "report", "plan": "plan"}.get(meta.get("doc_type", ""), "knowledge")
        fields = ("knowledge",) if kind in {"knowledge", "background"} else (
            (f"report:{_stage_of(meta)}",) if kind == "report" else ("plan",))
        key = (meta.get("experiment_id", ""), meta.get("release_id") or meta.get("plan_id", ""))
        out.append(Evidence(f"doc-{i}", _excerpt(passage.text, 800), passage.citation, kind, fields, key))
    return out


def _stage_of(meta: dict) -> str:
    number = int(meta.get("stage", "0") or 0)
    return next((name for name, index in STAGE_NUMBER.items() if index == number), "Record")


def read_history(root: Path, experiment: str, current: str | None) -> list[Evidence]:
    """Facts of up to five earlier verified runs of the experiment (round memory, re-verified)."""
    return [Evidence(f"history-{s.id}", s.text, s.citation, "history", ("history",),
                     (experiment, s.citation.split("/")[2] if s.citation.count("/") >= 2 else ""))
            for s in history(root, experiment, current)]


SUMMARIES = Path(__file__).resolve().parents[1] / "llm" / "summaries"


def _normalized(text: str) -> str:
    return " ".join(re.findall(r"[\w㐀-鿿]+", text.casefold()))


def find_summary(root: Path, question: str, scope, folder: Path | None = None) -> Evidence | None:
    """A reviewed summary whose topic or alias matches the question exactly, in the question's language.

    Each summary is a Markdown file in app/llm/summaries with YAML front matter: aliases, language, reviewed,
    fields (the required fields it answers), optional experiment and plan_id, and sources (path and sha256,
    relative to the agent folder). It is used only when `reviewed: true`, when its experiment and plan match the
    resolved scope, and when every source file still has the recorded hash; otherwise retrieval answers.
    """
    import hashlib

    import yaml

    from app.core.config import ROOT

    wanted = _normalized(question)
    for path in sorted((folder or SUMMARIES).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            continue
        _, front, body = text.split("---", 2)
        meta = yaml.safe_load(front) or {}
        if not meta.get("reviewed") or meta.get("language") != scope.language:
            continue
        if wanted not in {_normalized(alias) for alias in meta.get("aliases", [])}:
            continue
        if meta.get("experiment") and meta["experiment"] != scope.experiment:
            continue
        if meta.get("plan_id") and meta["plan_id"] != scope.plan_id:
            continue
        sources = meta.get("sources", [])
        stale = [s for s in sources if not (ROOT / s["path"]).is_file()
                 or hashlib.sha256((ROOT / s["path"]).read_bytes()).hexdigest() != s["sha256"]]
        if stale or not sources:
            continue  # a source changed since the summary was reviewed
        citation = sources[0]["path"] + (f" > {sources[0]['section']}" if sources[0].get("section") else "")
        return Evidence(f"summary-{path.stem}", body.strip(), citation, "summary",
                        tuple(meta.get("fields", ["knowledge"])), (meta.get("experiment", ""), meta.get("plan_id", "")),
                        {"plan_id": meta["plan_id"]} if meta.get("plan_id") else {})
    return None
