"""Evaluate Explain: orchestration (legacy vs graph), retrieval (TF-IDF vs vector vs hybrid), and answer mode.

    python -m evals.explain.run_eval answers      # legacy vs graph, same TF-IDF retriever and extractive answers
    python -m evals.explain.run_eval retrieval    # Recall@5 and MRR@5 of TF-IDF, vector and hybrid retrieval
    python -m evals.explain.run_eval generate     # extractive vs Gemini answers on the same evidence (graph)

Questions and labels: evals/explain/questions.yaml. Results: evals/explain/results/<step>.json and .md.
The answers step turns vector search off, so only the orchestration differs. The retrieval and generate steps
call Gemini (one query embedding per question; one generation per question).
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

FIELD_PATTERNS = {
    "primary_definition": r"round\.json#primary$", "evidence_type": r"round\.json#(primary|decision)$",
    "primary_effect": r"round\.json#online/effects/outcome$", "decision": r"round\.json#decision$",
    "release_gates": r"round\.json#release_gates$", "gates_passed": r"manifest\.json#gates_passed$",
    "monitoring": r"round\.json#monitoring$", "model": r"round\.json#model_selection$",
    "report:Monitor": r"09_monitor\.md", "history": r"results/(?!run009/)[^/]+/round\.json",
}


def load() -> list[dict]:
    return yaml.safe_load((HERE / "questions.yaml").read_text(encoding="utf-8"))["questions"]


def covered(field: str, citations: list[str], item: dict) -> bool:
    if field == "plan":
        plan = (item.get("scope") or {}).get("plan_id")
        target = rf"/plan/{plan}\.md" if plan else r"(/plan/[^/]+\.md|plan\.yaml)"
        return any(re.search(target, c) for c in citations)
    if field == "knowledge":
        relevant = (item.get("retrieval") or {}).get("relevant") or []
        return any(c.startswith(source) for source, _ in relevant for c in citations) if relevant else bool(citations)
    return any(re.search(FIELD_PATTERNS[field], c) for c in citations)


def scope_violations(citations: list[str], item: dict) -> list[str]:
    """Citations from another experiment, run or plan version than the question allows."""
    scope = item.get("scope") or {}
    bad = []
    for citation in citations:
        run = re.search(r"coupon_30d_retention/results/([^/]+)/", citation)
        plan = re.search(r"/plan/([^/]+)\.md", citation)
        other = re.search(r"experiments/(?!coupon_30d_retention/|README)([a-z0-9_]+)/", citation)
        if other:
            bad.append(citation)
        elif run and scope.get("release") and run.group(1) != scope["release"] and "history" not in item["fields"]:
            bad.append(citation)
        elif plan and scope.get("plan_id") and plan.group(1) != scope["plan_id"]:
            bad.append(citation)
    return bad


def endpoint_of(result: dict, engine: str) -> str:
    if "clarify" in result:
        return "clarify"
    if not result.get("citations"):
        stop = result.get("stop_reason")
        return "unavailable" if stop == "unavailable" else "no_evidence"
    if engine == "graph" and result.get("stop_reason") in {"partial", "no_new_action", "budget"}:
        return "partial"
    return "complete"


def simulated_as_observed(answer: str) -> bool:
    return bool(re.search(r"observed customers|real customers|真实用户|实测", answer)) and not re.search(
        r"simulat|模拟", answer)


def run_answers(engine: str, items: list[dict], generate: bool = False) -> list[dict]:
    from app.agents.catalog import experiments_root
    from app.agents.explain import explain
    from app.agents.explain_graph import explain_events

    root, rows = experiments_root(), []
    for item in items:
        context = item.get("context") or {}
        started = time.perf_counter()
        first_stage = first_text = None
        if engine == "graph":
            result = {}
            for event in explain_events(root, item["question"], generate=generate, **context,
                                        **({"source": "ui"} if context else {})):
                now = round(1000 * (time.perf_counter() - started))
                if event["type"] == "stage" and first_stage is None:
                    first_stage = now
                if event["type"] == "answer_delta" and first_text is None:
                    first_text = now
                if event["type"] == "complete":
                    result = event["result"]
                if event["type"] == "error":
                    result = {"error": event["message"], "citations": [], "answer": ""}
        else:
            result = explain(root, item["question"], engine="legacy")
        total = round(1000 * (time.perf_counter() - started))
        citations = result.get("citations", [])
        fields = item.get("fields", [])
        hit = [f for f in fields if covered(f, citations, item)]
        rows.append({
            "id": item["id"], "subset": item["subset"], "split": item["split"], "engine": engine,
            "language": "zh" if item["id"].endswith("zh") else "en",
            "expected_endpoint": item["endpoint"], "endpoint": endpoint_of(result, engine),
            "fields": fields, "fields_covered": hit, "coverage": len(hit) / len(fields) if fields else None,
            "scope_violations": scope_violations(citations, item),
            "simulated_as_observed": simulated_as_observed(result.get("answer", "")),
            "provider": result.get("provider"), "fallback": result.get("fallback"),
            "ms_total": total, "ms_first_stage": first_stage, "ms_first_text": first_text,
            "tools": [s.get("tool") for s in result.get("trace", []) if s.get("tool")],
            "stop_reason": result.get("stop_reason"), "citations": citations, "answer": result.get("answer", ""),
        })
    return rows


def percentile(values: list[float], q: float) -> float | None:
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


def summarize(rows: list[dict]) -> dict:
    with_fields = [r for r in rows if r["coverage"] is not None]
    compound = [r for r in with_fields if len(r["fields"]) >= 3]
    simple = [r for r in with_fields if len(r["fields"]) < 3]
    return {
        "questions": len(rows),
        "endpoint_correct": sum(r["endpoint"] == r["expected_endpoint"] for r in rows),
        "field_coverage_all": round(statistics.mean(r["coverage"] for r in with_fields), 3) if with_fields else None,
        "field_coverage_compound": round(statistics.mean(r["coverage"] for r in compound), 3) if compound else None,
        "field_coverage_simple": round(statistics.mean(r["coverage"] for r in simple), 3) if simple else None,
        "scope_violations": sum(bool(r["scope_violations"]) for r in rows),
        "scope_violations_heldout": sum(bool(r["scope_violations"]) for r in rows if r["split"] == "heldout"),
        "simulated_as_observed": sum(r["simulated_as_observed"] for r in rows),
        "ms_total_p50": percentile([r["ms_total"] for r in rows], 0.5),
        "ms_total_p95": percentile([r["ms_total"] for r in rows], 0.95),
        "ms_first_stage_p50": percentile([r["ms_first_stage"] for r in rows], 0.5),
        "ms_first_stage_p95": percentile([r["ms_first_stage"] for r in rows], 0.95),
        "ms_first_text_p50": percentile([r["ms_first_text"] for r in rows], 0.5),
        "ms_first_text_p95": percentile([r["ms_first_text"] for r in rows], 0.95),
    }


def answers() -> dict:
    os.environ["UPLIFT_RAG_VECTOR"] = "0"
    os.environ["UPLIFT_LLM_PROVIDER"] = "deterministic"
    from app.core.config import reset_settings

    reset_settings()
    items = load()
    rows = run_answers("legacy", items) + run_answers("graph", items)
    # The production setting: the same graph with hybrid retrieval (one Gemini query embedding per search).
    os.environ["UPLIFT_RAG_VECTOR"] = "1"
    reset_settings()
    hybrid = run_answers("graph", items)
    for row in hybrid:
        row["engine"] = "graph+hybrid"
    rows += hybrid
    summary = {engine: summarize([r for r in rows if r["engine"] == engine])
               for engine in ("legacy", "graph", "graph+hybrid")}
    return {"summary": summary, "rows": rows}


def _match(passage, relevant: list) -> bool:
    meta = passage.metadata
    source = meta.get("source_path", passage.citation.split(" > ")[0])
    section = meta.get("top_section", meta.get("section"))
    return any(source == s and (sec is None or section == sec) for s, sec in relevant)


def retrieval() -> dict:
    from app.core.config import get_settings
    from app.llm.plugins import RetrievalScope, load_plugins
    from app.llm.rag import fuse
    from app.llm.vector_index import VectorRetriever

    settings = get_settings()
    rag = load_plugins({**settings, "llm": {"plugins": ["rag"]}}).plugins[0]
    rag.vector = False
    from app.llm.rag import _current_hashes

    vector = VectorRetriever(settings)
    hashes = _current_hashes(settings)
    rows = []
    for item in load():
        spec = item.get("retrieval")
        if not spec:
            continue
        scope = RetrievalScope(frozenset(spec["doc_types"]), spec.get("experiment"), spec.get("release"),
                               spec.get("plan_id"))
        keyword = rag.retrieve_scoped(item["question"], 8, scope)
        from app.llm.plugins import Passage

        dense = [Passage(text, f"{source} > {section}", score, "rag", meta)
                 for source, section, text, score, meta in vector.search(item["question"], 8, hashes)
                 if scope.allows(meta)][:8]
        ranked = {"tfidf": keyword[:5], "vector": dense[:5], "hybrid": fuse([keyword, dense], keep=5, weights=[rag.keyword_weight, 1.0]),
                  "hybrid_k1.0": fuse([keyword, dense], keep=5),
                  **{f"hybrid_k{w}": fuse([keyword, dense], keep=5, weights=[w, 1.0]) for w in (0.25,)}}
        relevant = spec["relevant"]
        row = {"id": item["id"], "subset": item["subset"], "split": item["split"],
               "language": "zh" if item["id"].endswith("zh") else "en", "relevant": len(relevant)}
        for name, passages in ranked.items():
            hits = [i for i, p in enumerate(passages, 1) if _match(p, relevant)]
            found = {(p.metadata.get("source_path"), p.metadata.get("top_section", p.metadata.get("section")))
                     for p in passages if _match(p, relevant)}
            exact = [r for r in relevant if r[1] is not None]
            row[f"{name}_recall5"] = (len({tuple(r) for r in exact} & found) / len(exact) if exact
                                      else float(bool(hits))) if relevant else None
            row[f"{name}_mrr5"] = (1 / hits[0] if hits else 0.0) if relevant else None
            row[f"{name}_top"] = [p.citation for p in passages[:3]]
        rows.append(row)
    summary = {}
    for name in ("tfidf", "vector", "hybrid", "hybrid_k1.0", "hybrid_k0.25"):
        for group, keep in (("all", lambda r: True), ("en", lambda r: r["language"] == "en"),
                            ("zh", lambda r: r["language"] == "zh")):
            scored = [r for r in rows if r[f"{name}_recall5"] is not None and keep(r)]
            summary[f"{name}_{group}"] = {
                "recall5": round(statistics.mean(r[f"{name}_recall5"] for r in scored), 3),
                "mrr5": round(statistics.mean(r[f"{name}_mrr5"] for r in scored), 3), "n": len(scored)}
    return {"summary": summary, "rows": rows}


def generate() -> dict:
    os.environ["UPLIFT_LLM_PROVIDER"] = "deterministic"
    from app.core.config import reset_settings

    reset_settings()
    items = [i for i in load() if i["endpoint"] in {"complete", "partial"}]
    extractive = run_answers("graph", items)
    generated = []
    for item in items:  # paced under the free tier's per-minute limit
        generated += run_answers("graph", [item], generate=True)
        time.sleep(6)
    for row in generated:
        row["engine"] = "graph+gemini"
    rows = extractive + generated
    summary = {"extractive": summarize(extractive), "generative": summarize(generated),
               "generative_fallbacks": sum(bool(r["fallback"]) for r in generated)}
    return {"summary": summary, "rows": rows}


def write(step: str, data: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{step}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [f"# Explain evaluation · {step}", "", f"Run at {time.strftime('%Y-%m-%d %H:%M')} on "
             f"{len(data['rows'])} rows (draft labels in questions.yaml).", "", "```json",
             json.dumps(data["summary"], indent=2, ensure_ascii=False), "```", ""]
    (RESULTS / f"{step}.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(data["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "answers"
    write(step, {"answers": answers, "retrieval": retrieval, "generate": generate}[step]())
