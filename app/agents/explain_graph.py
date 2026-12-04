"""Explain · the LangGraph decision loop: Router → Planner → Executor (loop) → Reflector → Critic.

    Router     language, intents, experiment, run and plan version (app/agents/explain_scope.py)
    Planner    a short list of read-only tool calls and the fields the answer needs
    Executor   one tool call per step (app/agents/explain_tools.py); loops while steps and budget remain
    Reflector  checks that each required field came from the resolved scope; one targeted re-plan at most
    Critic     selects evidence and renders the answer (app/agents/explain_render.py)

Rules decide the plan and the completeness check; a language model is used only to order optional evidence
(UPLIFT_LLM_PROVIDER) or, in generation mode, to write the answer from verified evidence.

`explain_events` runs the graph in a worker thread and yields events as they happen:
    {"type": "stage", "key", "label", "elapsed"}     progress; repeated with a growing elapsed time while a
                                                     step waits on a slow tool
    {"type": "answer_delta", "text"}                 verified answer text
    {"type": "complete", "result"}  or  {"type": "error", "message"}    exactly one, last
"""

from __future__ import annotations

import json
import logging
import operator
import os
import queue
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, TypedDict

import httpx
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from app.agents import explain_render as render
from app.agents import explain_tools as tools
from app.agents.explain_scope import RUN_ID, Scope, resolve
from app.agents.explain_tools import Evidence
from app.core.config import get_settings
from app.llm.plugins import RetrievalScope, load_plugins

logger = logging.getLogger(__name__)

LABELS = {
    "en": {"resolve": "Resolving experiment and run", "scope": "Scope: {scope}",
           "read_round": "Reading the run record of {scope}", "read_report_section": "Reading the {stage} report of {scope}",
           "read_plan": "Reading the plan {plan}", "search_knowledge": "Searching knowledge and reports",
           "read_history": "Reading earlier runs of {experiment}", "read_summary": "Reading a reviewed summary",
           "tfidf": "Searching with keywords in the same scope", "verify": "Verifying sources",
           "replan": "Looking for missing evidence: {items}", "write": "Writing the answer"},
    "zh": {"resolve": "确定实验和轮次", "scope": "范围：{scope}", "read_round": "读取 {scope} 的轮次记录",
           "read_report_section": "读取 {scope} 的 {stage} 报告", "read_plan": "读取方案 {plan}",
           "search_knowledge": "检索知识库和报告", "read_history": "读取 {experiment} 的历史轮次",
           "read_summary": "读取已审核摘要", "tfidf": "在同一范围内改用关键词检索", "verify": "验证来源",
           "replan": "补查缺少的证据：{items}", "write": "撰写答案"},
}
ROUND_FIELDS = {"primary_definition", "evidence_type", "primary_effect", "decision", "release_gates",
                "gates_passed", "monitoring", "model"}
# A gap the first plan left, and the other source that can fill it (one targeted re-plan).
ALTERNATIVES = {
    "primary_effect": ("read_report_section", {"stage": "Online test"}, r"percentage point|effect|lift|difference"),
    "decision": ("read_report_section", {"stage": "Record"}, r"decision"),
    "release_gates": ("read_report_section", {"stage": "Record"}, r"gate"),
    "gates_passed": ("read_report_section", {"stage": "Record"}, r"gate"),
    "monitoring": ("read_report_section", {"stage": "Monitor"}, r"monitor|alert"),
    "plan": ("search_knowledge", {"doc_types": ["plan", "research"]}, r""),
    # No alternative for "knowledge": widening a term search to other documents found other experiments'
    # material; an honest "no matching evidence" is better.
}
EXPLICIT = {"question", "request", "ui"}


def _merge(left: dict, right: dict) -> dict:
    """Evidence reducer: one entry per (scope, citation); a retry of the same source keeps one copy."""
    return {**(left or {}), **(right or {})}


class ExplainState(TypedDict, total=False):
    question: str
    request: dict
    generate: bool
    scope: Scope
    steps: list[dict]
    cursor: int
    required: list[str]
    missing: list[str]
    evidence: Annotated[dict[str, Evidence], _merge]
    attempted: Annotated[list[str], operator.add]
    tool_count: int
    replan_count: int
    stop_reason: str
    error: str
    trace: Annotated[list[dict], operator.add]
    result: dict


def required_fields(scope: Scope) -> list[str]:
    need: list[str] = []
    intents = set(scope.intents)
    if "result" in intents:
        need += ["primary_definition", "evidence_type", "primary_effect"]
    if "release" in intents:
        need += ["decision", "release_gates", "gates_passed"]
    elif "decision" in intents:
        need += ["decision"]
    if "monitor" in intents:
        need += ["report:Monitor", "monitoring"]
    if "model" in intents:
        need += ["model"]
    if "history" in intents and scope.experiment:
        need += ["history"]
    if "plan" in intents:
        need += ["plan"]
    if "report" in intents and scope.stage and scope.release:
        need += [f"report:{scope.stage}"]
    if intents & {"term", "general"} and not (scope.release and intents == {"general"}):
        need += ["knowledge"]
    if scope.observed_requested and scope.release:
        need += ["evidence_type"]
    return list(dict.fromkeys(need))


def _knowledge_scope(scope: Scope, doc_types: list[str] | None = None) -> RetrievalScope:
    if doc_types is None:
        doc_types = ["knowledge", "guide"] if scope.intents == ["term"] else ["knowledge", "guide", "research"]
        if scope.release and "term" not in scope.intents:
            doc_types.append("report")
    return RetrievalScope(frozenset(doc_types), scope.experiment, scope.release, scope.plan_id)


def plan_steps(scope: Scope, required: list[str], question: str, summary: bool) -> list[dict]:
    steps: list[dict] = []
    if summary:
        steps.append({"tool": "read_summary", "args": {}})
    if scope.release and (set(required) & ROUND_FIELDS or "general" in scope.intents or "history" in scope.intents):
        steps.append({"tool": "read_round", "args": {}})
    for field in required:
        if field.startswith("report:"):
            steps.append({"tool": "read_report_section", "args": {"stage": field.split(":", 1)[1]}})
    if "plan" in required:
        historic = scope.release if scope.source == "question" and RUN_ID.search(question) else None
        steps.append({"tool": "read_plan", "args": {"release": historic}})
    if "history" in required:
        steps.append({"tool": "read_history", "args": {}})
    if "knowledge" in required or ("general" in scope.intents and scope.release):
        steps.append({"tool": "search_knowledge", "args": {}})
    return steps


def _signature(step: dict, scope: Scope) -> str:
    return json.dumps([step["tool"], step["args"], scope.experiment, scope.release, scope.plan_id], sort_keys=True)


def _scope_label(scope: Scope) -> str:
    return " / ".join(part for part in (scope.experiment, scope.release) if part)


def _key(item: Evidence) -> str:
    return f"{'/'.join(item.scope)}|{item.citation}"


class Context:
    def __init__(self, root: Path, client: httpx.Client | None, settings: dict):
        self.root, self.client, self.settings = root, client, settings
        cfg = settings.get("explain", {})
        self.max_tools = int(cfg.get("max_tool_calls", 4))
        self.max_replans = int(cfg.get("max_replans", 1))
        self.default_experiment = cfg.get("default_experiment", "coupon_30d_retention")
        self._plugins = None

    @property
    def plugins(self):
        if self._plugins is None:
            self._plugins = load_plugins(self.settings)
        return self._plugins


def build_graph(ctx: Context):
    def emit(event: dict) -> None:
        get_stream_writer()(event)

    def stage(where: Scope, key: str, **values) -> None:
        emit({"type": "stage", "key": key, "label": LABELS[where.language][key].format(**values)})

    def router(state: ExplainState) -> dict:
        started = time.perf_counter()
        request = state.get("request", {})
        scope = resolve(ctx.root, state["question"], experiment=request.get("experiment"),
                        release=request.get("release"), source=request.get("source"),
                        default_experiment=ctx.default_experiment)
        if scope.outcome == "ok" and scope.experiment and scope.release:
            stage(scope, "scope", scope=_scope_label(scope))
        return {"scope": scope, "tool_count": 0, "replan_count": 0,
                "trace": [{"node": "router", "intents": scope.intents, "scope": _scope_label(scope),
                           "source": scope.source, "outcome": scope.outcome,
                           "ms": round(1000 * (time.perf_counter() - started))}]}

    def planner(state: ExplainState) -> dict:
        scope = state["scope"]
        if "steps" not in state:  # first plan
            required = required_fields(scope)
            # The one-click example in generation mode skips reviewed summaries and writes a fresh answer.
            summary = None if state.get("generate") else tools.find_summary(ctx.root, state["question"], scope)
            rest = [f for f in required if not summary or f not in summary.fields]
            steps = plan_steps(scope, rest, state["question"], summary is not None)
            return {"steps": steps, "cursor": 0, "required": required,
                    "trace": [{"node": "planner", "required": required, "steps": [s["tool"] for s in steps]}]}
        done = set(state.get("attempted", []))
        steps = []
        for field in state.get("missing", []):
            if field in ALTERNATIVES:
                tool, args, _ = ALTERNATIVES[field]
                step = {"tool": tool, "args": {**args, "fills": field}}
                if _signature({"tool": tool, "args": args}, scope) not in done and step not in steps:
                    steps.append(step)
        stage(scope, "replan", items=", ".join(render.FIELD_LABELS[scope.language].get(m, m)
                                               for m in state.get("missing", [])))
        return {"steps": steps, "cursor": 0, "replan_count": state.get("replan_count", 0) + 1,
                "trace": [{"node": "planner", "replan": [s["tool"] for s in steps]}]}

    def executor(state: ExplainState) -> dict:
        scope, step = state["scope"], state["steps"][state["cursor"]]
        tool, args = step["tool"], {k: v for k, v in step["args"].items() if k != "fills"}
        signature = _signature({"tool": tool, "args": args}, scope)
        update: dict[str, Any] = {"cursor": state["cursor"] + 1}
        if signature in state.get("attempted", []):
            return {**update, "trace": [{"node": "executor", "tool": tool, "skipped": "repeated"}]}
        values = {"scope": _scope_label(scope), "stage": args.get("stage", ""), "experiment": scope.experiment or "",
                  "plan": scope.plan_id or scope.experiment or ""}
        stage(scope, tool, **values)
        started = time.perf_counter()
        found: list[Evidence] = []
        error = None
        try:
            found = _run_tool(ctx, state, tool, args)
        except (ValueError, OSError, KeyError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            if tool == "read_round" and scope.source in EXPLICIT:
                # The named run failed verification: the caller gets the existing verification error.
                return {**update, "error": str(exc), "stop_reason": "verification_failed",
                        "attempted": [signature], "tool_count": state.get("tool_count", 0) + 1,
                        "trace": [{"node": "executor", "tool": tool, "error": error}]}
        fills = step["args"].get("fills")
        if fills and found:
            pattern = ALTERNATIVES[fills][2]
            import re

            found = [Evidence(e.id, e.text, e.citation, e.kind, e.fields + (fills,), e.scope, e.values)
                     if re.search(pattern, e.text, re.IGNORECASE) else e for e in found]
        if tool == "search_knowledge" and getattr(ctx.plugins.plugins[0] if ctx.plugins.plugins else None,
                                                  "last_route", "") == "tfidf-fallback":
            stage(scope, "tfidf")
        return {**update, "evidence": {_key(e): e for e in found}, "attempted": [signature],
                "tool_count": state.get("tool_count", 0) + 1,
                "trace": [{"node": "executor", "tool": tool, "args": args, "hits": len(found), "error": error,
                           "ms": round(1000 * (time.perf_counter() - started))}]}

    def reflector(state: ExplainState) -> dict:
        scope = state["scope"]
        stage(scope, "verify")
        covered: set[str] = set()
        for item in state.get("evidence", {}).values():
            if item.kind in {"round", "report"} and item.scope[:2] != (scope.experiment, scope.release):
                continue  # another run's record never stands in for the resolved run
            if item.kind == "plan" and scope.experiment and item.scope[0] != scope.experiment:
                continue
            covered.update(item.fields)
        missing = [f for f in state.get("required", []) if f not in covered]
        primary = next((e for e in state.get("evidence", {}).values() if e.id == "primary"), None)
        if scope.observed_requested and primary and primary.values.get("evidence_type") == "simulation":
            missing.append("observed_outcome")  # no real-customer estimate exists for a simulated run
        fillable = [m for m in missing if m in ALTERNATIVES]
        new_actions = any(_signature({"tool": ALTERNATIVES[m][0], "args": ALTERNATIVES[m][1]}, scope)
                          not in state.get("attempted", []) for m in fillable)
        if fillable and new_actions and state.get("replan_count", 0) < ctx.max_replans \
                and state.get("tool_count", 0) < ctx.max_tools:
            reason = "replan"
        elif not missing:
            reason = "complete"
        elif state.get("tool_count", 0) >= ctx.max_tools:
            reason = "budget"
        elif fillable and not new_actions:
            reason = "no_new_action"
        else:
            reason = "partial"
        return {"missing": missing, "stop_reason": reason,
                "trace": [{"node": "reflector", "missing": missing, "decision": reason}]}

    def critic(state: ExplainState) -> dict:
        scope = state["scope"]
        stage(scope, "write")
        evidence = list(state.get("evidence", {}).values())
        missing = [m for m in state.get("missing", []) if m != "evidence_type"]
        links = render.page_links(ctx.root, scope, evidence)
        if not evidence:
            text = render.message(scope.language, "none")
            emit({"type": "answer_delta", "text": text})
            return {"result": {"provider": "deterministic", "answer": text, "citations": [],
                               "page_links": links, "scope": scope.as_dict(), "language": scope.language}}
        needed, optional = render.order_evidence(evidence, state.get("required", []))
        provider = os.environ.get("UPLIFT_LLM_PROVIDER", "deterministic").lower()
        fallback = None
        if state.get("generate"):
            selected = (needed + _local_order(state["question"], optional))[:8]
            try:
                stream = render.generative(state["question"], scope, ctx.root, selected, ctx.client)
                while True:
                    emit({"type": "answer_delta", "text": next(stream)[1]})
            except StopIteration as done:
                paragraphs, cited = done.value
                notes = render._notes(scope, ctx.root, cited, missing, {e.id: i for i, e in enumerate(cited, 1)})
                if notes:
                    emit({"type": "answer_delta", "text": "\n\n" + "\n\n".join(notes)})
                return {"result": _result("gemini", None, paragraphs + notes, cited, links, scope)}
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
                fallback = type(exc).__name__
                logger.warning("Explain: generation failed (%s: %s); using verified excerpts.", fallback, exc)
                emit({"type": "reset"})
                provider = "deterministic"
        # A focused question gets at most two extra facts; a broad one fills up to six.
        broad = bool(set(scope.intents) & {"term", "general"}) or not needed
        room = max(0, 6 - len(needed)) if broad else max(0, min(2, 6 - len(needed)))
        chosen = _local_order(state["question"], optional)[:room]
        reviewed = all(e.kind == "summary" for e in evidence)  # a reviewed summary needs no model call
        if provider != "deterministic" and not state.get("generate") and not reviewed:
            # The provider orders this answer's evidence IDs; required evidence stays first either way.
            try:
                from app.agents.explain import _order_with_provider

                ids = _order_with_provider(provider, state["question"], needed + optional, ctx.client)
                lookup = {e.id: e for e in optional}
                chosen = [lookup[i] for i in ids if i in lookup][:room]
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError,
                    StopIteration) as exc:
                fallback = type(exc).__name__
                logger.warning("Explain: provider %s failed (%s: %s); using deterministic evidence order.",
                               provider, fallback, exc)
                provider = "deterministic"
        if reviewed:
            provider = "deterministic"
        selected = needed + chosen
        paragraphs = render.extractive(ctx.root, scope, selected, missing)
        for i, paragraph in enumerate(paragraphs):
            emit({"type": "answer_delta", "text": ("\n\n" if i else "") + paragraph})
        return {"result": _result(provider, fallback, paragraphs, selected, links, scope)}

    def clarify(state: ExplainState) -> dict:
        scope = state["scope"]
        emit({"type": "answer_delta", "text": scope.message})
        return {"result": {"provider": "deterministic", "answer": scope.message, "citations": [],
                           "clarify": {"field": "experiment", "options": scope.options},
                           "scope": scope.as_dict(), "page_links": [], "language": scope.language}}

    def unavailable(state: ExplainState) -> dict:
        scope = state["scope"]
        emit({"type": "answer_delta", "text": scope.message})
        return {"result": {"provider": "deterministic", "answer": scope.message, "citations": [],
                           "scope": scope.as_dict(), "page_links": [], "language": scope.language}}

    def failed(state: ExplainState) -> dict:
        scope = state["scope"]
        return {"error": state.get("error") or scope.message}

    graph = StateGraph(ExplainState)
    for name, node in (("router", router), ("planner", planner), ("executor", executor), ("reflector", reflector),
                       ("critic", critic), ("clarify", clarify), ("unavailable", unavailable), ("failed", failed)):
        graph.add_node(name, node)
    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", lambda s: {"ok": "planner", "clarify": "clarify",
                                                     "unavailable": "unavailable"}.get(s["scope"].outcome, "failed"))
    graph.add_conditional_edges("planner", lambda s: "executor" if s["steps"] else "reflector")
    graph.add_conditional_edges("executor", lambda s: "failed" if s.get("error") else (
        "executor" if s["cursor"] < len(s["steps"]) and s.get("tool_count", 0) < ctx.max_tools else "reflector"))
    graph.add_conditional_edges("reflector", lambda s: "planner" if s["stop_reason"] == "replan" else "critic")
    for name in ("critic", "clarify", "unavailable", "failed"):
        graph.add_edge(name, END)
    return graph.compile()


def _local_order(question: str, items: list[Evidence]) -> list[Evidence]:
    """Word overlap with the question; ties keep tool order (scoped search results are already ranked)."""
    import re

    words = set(re.findall(r"\w+", question.casefold()))
    return sorted(items, key=lambda e: -len(words & set(re.findall(r"\w+", e.text.casefold()))))


def _result(provider: str, fallback: str | None, paragraphs: list[str], cited: list[Evidence], links: list[dict],
            scope: Scope) -> dict:
    return {"provider": provider, "fallback": fallback, "answer": "\n\n".join(paragraphs),
            "citations": [e.citation for e in cited], "page_links": links, "scope": scope.as_dict(),
            "language": scope.language}


def _run_tool(ctx: Context, state: ExplainState, tool: str, args: dict) -> list[Evidence]:
    scope, question = state["scope"], state["question"]
    if tool == "read_round":
        return tools.read_round(ctx.root, scope.experiment, scope.release)
    if tool == "read_report_section":
        return tools.read_report_section(ctx.root, scope.experiment, scope.release, args["stage"], question)
    if tool == "read_plan":
        return tools.read_plan(ctx.root, scope.experiment, scope.plan_id, question, args.get("release"))
    if tool == "read_history":
        return tools.read_history(ctx.root, scope.experiment, scope.release)
    if tool == "read_summary":
        found = tools.find_summary(ctx.root, question, scope)
        return [found] if found else []
    if tool == "search_knowledge":
        return tools.search_knowledge(ctx.plugins, question, _knowledge_scope(scope, args.get("doc_types")))
    raise ValueError(f"Unknown tool {tool}")


def explain_events(root: Path, question: str, *, experiment: str | None = None, release: str | None = None,
                   source: str | None = None, client: httpx.Client | None = None, generate: bool | None = None,
                   settings: dict | None = None, tick: float = 0.5) -> Iterator[dict]:
    """Run the graph and yield progress, answer text and exactly one final complete or error event."""
    if not question.strip() or len(question) > 2000:
        raise ValueError("Ask a question of 1–2000 characters.")
    from app.agents.explain_scope import language

    settings = settings or get_settings()
    lang = language(question)
    if generate is None:
        generate = bool(settings.get("explain", {}).get("generate", False))
    generate = generate and bool(os.environ.get("GEMINI_API_KEY"))
    ctx = Context(root, client, settings)
    started = time.perf_counter()
    events: queue.Queue = queue.Queue()
    current = {"type": "stage", "key": "resolve", "label": LABELS[lang]["resolve"], "elapsed": 0.0}
    yield dict(current)  # before any blocking work
    state_in: ExplainState = {"question": question, "generate": generate,
                              "request": {"experiment": experiment, "release": release, "source": source}}

    def work() -> None:
        try:
            final = None
            for mode, chunk in build_graph(ctx).stream(state_in, stream_mode=["custom", "values"]):
                if mode == "custom":
                    events.put(("event", chunk))
                else:
                    final = chunk
            events.put(("done", final))
        except Exception as exc:  # reported to the caller as the one error event
            events.put(("exception", exc))

    worker = threading.Thread(target=work, name="explain-graph", daemon=True)
    worker.start()
    stage_started = time.perf_counter()
    while True:
        try:
            kind, payload = events.get(timeout=tick)
        except queue.Empty:
            yield {**current, "elapsed": round(time.perf_counter() - stage_started, 1)}
            continue
        if kind == "event":
            if payload.get("type") == "stage":
                stage_started = time.perf_counter()
                current = {**payload, "elapsed": 0.0}
                yield dict(current)
            else:
                yield payload
        elif kind == "exception":
            logger.exception("Explain graph failed", exc_info=payload)
            yield {"type": "error", "message": str(payload) or type(payload).__name__}
            return
        else:
            final = payload or {}
            elapsed = round(1000 * (time.perf_counter() - started))
            if final.get("error"):
                logger.info("Explain: %s", json.dumps({"question_chars": len(question), "stop": "error",
                                                        "trace": final.get("trace", []), "ms": elapsed}, default=str))
                yield {"type": "error", "message": final["error"]}
                return
            result = {**final["result"], "trace": final.get("trace", []),
                      "stop_reason": final.get("stop_reason", final["scope"].outcome), "ms": elapsed}
            logger.info("Explain: %s", json.dumps({"stop": result["stop_reason"], "provider": result["provider"],
                                                   "citations": len(result["citations"]), "ms": elapsed,
                                                   "trace": result["trace"]}, default=str))
            yield {"type": "complete", "result": result}
            return


LEGACY_FIELDS = ("provider", "fallback", "answer", "citations")


def run(root: Path, question: str, **kwargs) -> dict:
    """Synchronous answer: the legacy fields of the final result. Raises ValueError on a verification error."""
    for event in explain_events(root, question, **kwargs):
        if event["type"] == "error":
            raise ValueError(event["message"])
        if event["type"] == "complete":
            result = event["result"]
            projected = {key: result[key] for key in LEGACY_FIELDS if key in result}
            if "clarify" in result:
                projected["clarify"] = result["clarify"]
            return projected
    raise RuntimeError("The Explain graph ended without a result.")
