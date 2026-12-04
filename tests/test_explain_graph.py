"""Explain graph (LangGraph) and scoped RAG: scope rules, the decision loop, streaming, generation and links.

Every test builds a small experiments folder: the coupon plan (registered), its plan document, and runs whose
round.json and reports are written here, so the expected numbers are known. No network is used.
"""

from __future__ import annotations

import copy
import json
import threading
import time
from pathlib import Path

import httpx
import pytest

from app.agents import explain_graph as graph
from app.agents import explain_render as render
from app.agents import explain_tools as tools
from app.agents.explain import explain
from app.agents.explain_scope import language, resolve
from app.agents.record import digest, write_json
from app.core.config import ROOT, get_settings
from app.llm.plugins import Passage, RetrievalScope, register_plugin

EXPERIMENT = "coupon_30d_retention"
PLAN_DOC = "coupon_30d_retention_01.md"
ONLINE = {"outcome": {"effect": 0.0047, "lower": 0.0025, "upper": 0.0069, "confidence": 0.95, "n": 80177}}
GATES = {"data_checks": True, "offline_policy_evaluated": True, "offline_profit_noninferiority": False,
         "online_and_guardrail_evidence": True, "monitoring_healthy": True}
REPORTS = {
    "08_online_test.md": "# Step 8 · Online test\n\n## What the test compares\n\nCandidate against incumbent.\n",
    "09_monitor.md": "# Step 9 · Monitor\n\n## What is monitored, and what it is compared with\n\n"
                     "Feature drift (PSI), label maturity, overlap and arm effects are compared with the online "
                     "test.\n\n## Tab: Alert log and promotion gate\n\nNo alert fired.\n",
    "10_record.md": "# Step 10 · Record\n\n## Stage summary\n\nEvery stage passed its checks.\n",
}


def _settings(plugins=(), **explain_cfg):
    settings = copy.deepcopy(get_settings())
    settings["llm"] = {"plugins": list(plugins)}
    settings["explain"] = {**settings.get("explain", {}), "engine": "graph", "generate": False, **explain_cfg}
    return settings


def make_root(tmp_path: Path, experiment: str = EXPERIMENT) -> Path:
    root = tmp_path / "experiments"
    plan = (ROOT / "experiments" / EXPERIMENT / "plan" / "plan.yaml").read_text(encoding="utf-8")
    folder = root / experiment / "plan"
    folder.mkdir(parents=True)
    (folder / "plan.yaml").write_text(plan.replace(f"experiment_id: {EXPERIMENT}", f"experiment_id: {experiment}"),
                                      encoding="utf-8")
    (folder / PLAN_DOC).write_text(
        "# coupon_30d_retention: experiment plan\n\n## 1. Question\n\nDoes the coupon raise the 30-day reorder "
        "rate?\n\n## 2. Treatment and control\n\nArms: no coupon, 5%, 15% and 25% coupons.\n\n## 3. Index\n\n"
        "The primary metric's denominator is every customer with a completed campaign order.\n", encoding="utf-8")
    return root


def make_run(root: Path, release: str, *, experiment: str = EXPERIMENT, gates: dict | None = GATES,
             reports: dict | None = None, decision: str = "advance") -> Path:
    folder = root / experiment / "results" / release
    folder.mkdir(parents=True)
    record = {"experiment_id": experiment, "release_id": release, "simulation": True,
              "primary": "A completed order in the 7-day campaign and a second within 30 days",
              "decision": decision, "read_at": "2026-07-16T04:00:00+00:00", "actions": ["No coupon", "5% coupon"],
              "online": {"early": {"decision": "wait"}, "effects": ONLINE},
              "monitoring": {"status": "pass", "outside_share": 0.0001}}
    if gates is not None:
        record["release_gates"] = gates
    write_json(folder / "round.json", record)
    for name, text in (REPORTS if reports is None else reports).items():
        (folder / name).write_text(text, encoding="utf-8")
    artifacts = {path.name: digest(path) for path in folder.iterdir()}
    write_json(folder / "manifest.json", {"experiment_id": experiment, "release_id": release, "report_format": 3,
                                         "gates_passed": all((gates or {}).values()) if gates else False,
                                         "simulation": True, "decision": decision, "artifacts": artifacts})
    time.sleep(0.02)  # newest first is by the results folder's modification time
    return folder


def ask(root: Path, question: str, settings=None, **kwargs) -> dict:
    """The final result of the event stream (all fields, with trace)."""
    events = list(graph.explain_events(root, question, settings=settings or _settings(), **kwargs))
    assert [e["type"] for e in events].count("complete") + [e["type"] for e in events].count("error") == 1
    assert events[-1]["type"] in {"complete", "error"}
    return events[-1].get("result") or {"error": events[-1]["message"]}


def tools_used(result: dict) -> list[str]:
    return [step["tool"] for step in result["trace"] if step.get("tool") and not step.get("skipped")]


@pytest.fixture(autouse=True)
def _no_provider(monkeypatch):
    monkeypatch.setenv("UPLIFT_LLM_PROVIDER", "deterministic")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


class Cards:
    """A scoped knowledge plugin with one card per term."""

    name = "cards"

    def __init__(self, settings=None):
        pass

    def retrieve(self, query, k):
        return []

    def retrieve_scoped(self, query, k, scope):
        cards = [Passage("The Qini coefficient measures ranking quality against random targeting.",
                         "docs/tech knowledge/evaluation_metrics.md > Qini", 0.9, self.name, {"doc_type": "knowledge"})]
        return [p for p in cards if scope.allows(p.metadata) and "qini" in query.casefold()]


register_plugin("cards", Cards)


# ---- scope ----------------------------------------------------------------------------------------------

def test_language_rule():
    assert language("Qini 是什么？") == "zh" and language("What is 满减券?") == "en"
    assert language("这轮为什么还不能发布？") == "zh" and language("Why was it held?") == "en"


def test_term_question_reads_only_the_knowledge_cards_without_any_run(tmp_path):
    root = make_root(tmp_path)
    result = ask(root, "What is Qini?", _settings(["cards"]))
    assert tools_used(result) == ["search_knowledge"]
    assert result["citations"] == ["docs/tech knowledge/evaluation_metrics.md > Qini"]


def test_plan_question_without_runs_returns_the_registered_plan_and_its_link(tmp_path):
    root = make_root(tmp_path)
    result = ask(root, "What is the coupon experiment plan?")
    assert tools_used(result) == ["read_plan"]
    assert all(c.startswith(f"experiments/{EXPERIMENT}/plan/{PLAN_DOC}") for c in result["citations"])
    assert result["page_links"][0]["url"] == f"?page=plan&run={EXPERIMENT}&plan=coupon_30d_retention_01"
    assert result["page_links"][0]["label"] == "Open coupon_30d_retention_01"


def test_newest_run_is_the_default_and_moves_with_a_new_run(tmp_path):
    root = make_root(tmp_path)
    make_run(root, "run001")
    assert resolve(root, "What did the online test show?").release == "run001"
    make_run(root, "run002")
    scope = resolve(root, "What did the online test show?")
    assert (scope.release, scope.source) == ("run002", "default")
    assert resolve(root, "What did run001 show?").release == "run001"  # a named older run is kept
    assert resolve(root, "Explain it", experiment=EXPERIMENT, release="run001", source="ui").release == "run001"
    links = ask(root, "How does monitoring work?")["page_links"]
    assert links[0]["url"] == "?page=run&run=coupon_30d_retention_01-run002&stage=9"


def test_experiment_without_runs_states_what_is_available(tmp_path):
    root = make_root(tmp_path)
    make_run(root, "run001")
    result = ask(root, "What were the results of the auto loan experiment?")
    assert result["answer"] == ("The lab has no recorded run for the auto loan experiment yet. "
                                "Run results are currently available for the coupon experiment.")
    assert result["citations"] == [] and "fallback" not in result


def test_same_run_name_in_two_experiments_asks_which_one(tmp_path):
    root = make_root(tmp_path)
    make_root(tmp_path / "x", "coupon_followup")
    (tmp_path / "x" / "experiments" / "coupon_followup").rename(root / "coupon_followup")
    make_run(root, "run001")
    make_run(root, "run001", experiment="coupon_followup")
    result = ask(root, "What did run001 show?")
    assert result["clarify"]["options"] == [EXPERIMENT, "coupon_followup"]
    assert "run001" in result["answer"]


def test_named_run_that_fails_verification_raises_the_existing_error(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    folder = make_run(root, "run001")
    (folder / "round.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("app.agents.explain.get_settings", lambda: _settings())
    with pytest.raises(ValueError, match="run001"):
        explain(root, "What did the online test show?", folder=folder)
    # The newest run failing its check is stated; an older run never stands in for it.
    import os

    make_run(root, "run000")
    os.utime(root / EXPERIMENT / "results" / "run000", (1_000, 1_000))  # newest first is by folder time
    os.utime(folder, (2_000, 2_000))  # run001, which fails its check, is the newest
    result = ask(root, "What did the online test show?")
    assert "integrity check" in result["answer"] and result["citations"] == []


# ---- the decision loop ----------------------------------------------------------------------------------

def test_release_question_gets_the_effect_and_the_failed_gate(tmp_path):
    root = make_root(tmp_path)
    make_run(root, "run009")
    result = ask(root, "How much did the primary outcome improve, and why didn't the run qualify for release?")
    answer = result["answer"]
    assert answer.startswith("The lab currently has run results for the coupon experiment only. "
                             "This answer uses its latest run (`run009`).")
    assert "+0.47 percentage points (95% CI +0.25 to +0.69)" in answer
    assert "Release gates failed: offline profit noninferiority check." in answer
    assert result["citations"][:2] == [f"{EXPERIMENT}/results/run009/round.json#primary",
                                       f"{EXPERIMENT}/results/run009/round.json#online/effects/outcome"]
    assert f"{EXPERIMENT}/results/run009/manifest.json#gates_passed" in result["citations"]
    assert result["stop_reason"] == "complete" and tools_used(result) == ["read_round"]


def test_real_customer_question_says_the_run_was_simulated(tmp_path):
    root = make_root(tmp_path)
    make_run(root, "run009")
    answer = ask(root, "How much did it improve for real customers?")["answer"]
    assert "Run `run009` used simulated customers. Measuring the effect on real customers would require " \
           "observed outcomes from a customer trial." in answer


def test_missing_gates_are_looked_up_once_in_the_record_report(tmp_path):
    root = make_root(tmp_path)
    reports = {**REPORTS, "10_record.md": "# Step 10\n\n## Release gate\n\nThe offline profit gate failed.\n"}
    make_run(root, "run001", gates=None, reports=reports)
    result = ask(root, "Why didn't the run qualify for release?")
    assert tools_used(result) == ["read_round", "read_report_section"]
    assert "The offline profit gate failed." in result["answer"]
    assert result["stop_reason"] == "complete"


def test_a_gap_that_cannot_be_filled_stops_after_one_replan(tmp_path):
    root = make_root(tmp_path)
    make_run(root, "run001", gates=None)  # the Record report has no gate text either
    result = ask(root, "Why didn't the run qualify for release?")
    assert tools_used(result).count("read_report_section") == 1
    assert sum(1 for step in result["trace"] if step.get("replan") is not None) == 1
    assert result["stop_reason"] in {"partial", "no_new_action"}
    assert "I could not find the release gates in the evidence." in result["answer"]


# ---- language ---------------------------------------------------------------------------------------------

def test_chinese_question_gets_chinese_progress_opening_and_facts(tmp_path):
    root = make_root(tmp_path)
    make_run(root, "run009")
    events = list(graph.explain_events(root, "这轮为什么还不能发布？", settings=_settings()))
    stages = [e["label"] for e in events if e["type"] == "stage"]
    assert stages[0] == "确定实验和轮次" and "撰写答案" in stages
    answer = events[-1]["result"]["answer"]
    assert answer.startswith("目前 lab 只有发券实验有运行结果。本回答使用其最新一轮（`run009`）。")
    assert "发布条件中未通过：离线利润非劣检验" in answer
    assert ask(root, "什么是满减券？")["answer"] == "没有找到相关证据。"


def test_provider_timeout_falls_back_in_the_question_language(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    make_run(root, "run009")
    monkeypatch.setenv("UPLIFT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def slow(request):
        raise httpx.ReadTimeout("timed out", request=request)

    with httpx.Client(transport=httpx.MockTransport(slow)) as client:
        result = ask(root, "这轮为什么还不能发布？", client=client)
    assert result["provider"] == "deterministic" and result["fallback"] == "ReadTimeout"
    assert result["answer"].startswith("目前 lab")


# ---- streaming --------------------------------------------------------------------------------------------

class Blocking:
    """A retriever that waits until the test releases it."""

    name = "blocking"
    gate = threading.Event()

    def __init__(self, settings=None):
        pass

    def retrieve(self, query, k):
        return []

    def retrieve_scoped(self, query, k, scope):
        assert Blocking.gate.wait(10)
        return [Passage("Qini compares targeting with random.", "docs/tech knowledge/evaluation_metrics.md > Qini",
                        0.9, self.name, {"doc_type": "knowledge"})]


register_plugin("blocking", Blocking)


def test_progress_streams_while_retrieval_blocks_and_ends_with_one_terminal_event(tmp_path):
    root = make_root(tmp_path)
    Blocking.gate.clear()
    events = graph.explain_events(root, "What is Qini?", settings=_settings(["blocking"]), tick=0.05)
    seen = []
    for event in events:
        seen.append(event)
        waits = [e["elapsed"] for e in seen if e["type"] == "stage" and e["key"] == "search_knowledge"]
        if len(waits) >= 4:
            break
    assert seen[0]["key"] == "resolve"  # the first event comes before any retrieval
    assert waits == sorted(waits) and waits[-1] > 0
    assert not any(e["type"] == "answer_delta" for e in seen)
    Blocking.gate.set()
    rest = list(events)
    assert [e["key"] for e in rest if e["type"] == "stage" and not e["elapsed"]][:2] == ["verify", "write"]
    assert [e["type"] for e in rest if e["type"] in {"complete", "error"}] == ["complete"]
    assert rest[-1]["type"] == "complete"


def test_stream_and_sync_return_the_same_legacy_fields(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    make_run(root, "run009")
    monkeypatch.setattr("app.agents.explain.get_settings", lambda: _settings())
    for question in ("Why didn't the run qualify for release?", "Explain the weather"):
        streamed = ask(root, question)
        synced = explain(root, question)
        assert synced == {k: streamed[k] for k in ("provider", "fallback", "answer", "citations") if k in streamed}
    assert explain(root, "Explain the weather") == {"provider": "deterministic", "answer":
                                                     "No matching evidence was found.", "citations": []}


# ---- generation mode --------------------------------------------------------------------------------------

def _sse(*pieces: str) -> bytes:
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': p}}]})}\n\n" for p in pieces]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def test_generation_keeps_only_sentences_that_pass_the_checks(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    make_run(root, "run009")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    body = _sse("The candidate raised the rate by {{primary_effect}} [2]. ",
                "It lifted revenue by 12 percent [2]. ",  # a number the evidence does not hold: dropped
                "The run did not pass the release gates [5].")

    def respond(request):
        assert json.loads(request.read())["stream"] is True
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        events = list(graph.explain_events(root, "How much did the primary outcome improve, and why didn't the "
                                           "run qualify for release?", settings=_settings(), client=client,
                                           generate=True))
    result = events[-1]["result"]
    assert result["provider"] == "gemini"
    assert "+0.47 percentage points (95% CI +0.25 to +0.69) [1]" in result["answer"]
    assert "12 percent" not in result["answer"] and "{{" not in result["answer"]
    assert result["citations"][0].endswith("#online/effects/outcome")
    streamed = "".join(e["text"] for e in events if e["type"] == "answer_delta")
    assert "12 percent" not in streamed


def test_generation_that_fails_every_check_falls_back_to_excerpts(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    make_run(root, "run009")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def respond(request):
        return httpx.Response(200, content=_sse("Revenue rose 40 percent."), headers={"content-type": "text/event-stream"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        events = list(graph.explain_events(root, "Why didn't the run qualify for release?", settings=_settings(),
                                           client=client, generate=True))
    result = events[-1]["result"]
    assert result["provider"] == "deterministic" and result["fallback"] == "ValueError"
    assert "reset" in [e["type"] for e in events] and "40 percent" not in result["answer"]


def test_check_sentence():
    evidence = [tools.Evidence("a", "Effect +0.47 percentage points, n = 80,177.", "x#a", "round")]
    values = {"primary_effect": "+0.47 percentage points"}
    assert render.check_sentence("It rose by {{primary_effect}} [1].", evidence, values) == \
        "It rose by +0.47 percentage points [1]."
    assert render.check_sentence("The test had 80,177 users [1].", evidence, values)
    assert render.check_sentence("It rose by 3 points [1].", evidence, values) is None
    assert render.check_sentence("It rose [2].", evidence, values) is None
    assert render.check_sentence("It rose.", evidence, values) is None
    assert render.check_sentence("In `run009` it rose [1].", evidence, values)


# ---- reviewed summaries -----------------------------------------------------------------------------------

def test_reviewed_summary_answers_without_a_model_and_expires_with_its_source(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    source = ROOT / "experiments" / EXPERIMENT / "plan" / PLAN_DOC
    folder = tmp_path / "summaries"
    folder.mkdir()

    def write(sha: str, reviewed: bool = True) -> None:
        (folder / "coupon_plan.md").write_text(
            f"---\naliases: ['What is the coupon experiment plan?']\nlanguage: en\nreviewed: {str(reviewed).lower()}\n"
            f"fields: [plan]\nexperiment: {EXPERIMENT}\nplan_id: coupon_30d_retention_01\nsources:\n"
            f"  - path: experiments/{EXPERIMENT}/plan/{PLAN_DOC}\n    sha256: {sha}\n---\n"
            "Four arms test coupon sizes against no coupon.\n", encoding="utf-8")

    monkeypatch.setattr(tools, "SUMMARIES", folder)
    monkeypatch.setenv("UPLIFT_LLM_PROVIDER", "openai")  # any model call would fail: there is no client or key
    import hashlib

    write(hashlib.sha256(source.read_bytes()).hexdigest())
    result = ask(root, "What is the coupon experiment plan?")
    assert tools_used(result) == ["read_summary"]
    assert result["answer"] == "Four arms test coupon sizes against no coupon. [1]"
    assert (result["provider"], result["fallback"]) == ("deterministic", None)  # no model was asked
    write("0" * 64)  # the plan changed since review
    assert tools_used(ask(root, "What is the coupon experiment plan?")) == ["read_plan"]
    write(hashlib.sha256(source.read_bytes()).hexdigest(), reviewed=False)
    assert tools_used(ask(root, "What is the coupon experiment plan?")) == ["read_plan"]


# ---- retrieval --------------------------------------------------------------------------------------------

def test_retrieval_scope_filters():
    scope = RetrievalScope(frozenset({"report", "knowledge"}), EXPERIMENT, "run009")
    assert scope.allows({"doc_type": "knowledge"})
    assert scope.allows({"doc_type": "report", "experiment_id": EXPERIMENT, "release_id": "run009"})
    assert not scope.allows({"doc_type": "report", "experiment_id": EXPERIMENT, "release_id": "run008"})
    assert not scope.allows({"doc_type": "report", "experiment_id": "other", "release_id": "run009"})
    assert not scope.allows({"doc_type": "plan", "experiment_id": EXPERIMENT})
    assert not scope.allows({})  # passages without metadata never pass a scoped filter


def test_reciprocal_rank_fusion_dedupes_sections():
    from app.llm.rag import fuse

    def p(citation, top):
        return Passage(citation, citation, 1.0, "rag", {"source_path": citation.split(" > ")[0], "top_section": top})

    keyword = [p("a.md > Qini", "Qini"), p("b.md > CUPED", "CUPED")]
    dense = [p("b.md > CUPED > detail", "CUPED"), p("c.md > Qini in Chinese", "Qini in Chinese")]
    fused = fuse([keyword, dense], keep=3)
    assert [x.citation.split(" > ")[0] for x in fused] == ["b.md", "a.md", "c.md"]


def test_vector_snapshot_publishes_after_checks_and_drops_changed_sources(tmp_path):
    pytest.importorskip("llama_index.core")
    from llama_index.core.embeddings import MockEmbedding

    from app.llm import vector_index

    cards = tmp_path / "cards"
    cards.mkdir()
    (cards / "metrics.md").write_text("# Metrics\n\n## Qini\n\nRanking quality.\n\n## AUUC\n\nArea.\n",
                                      encoding="utf-8")
    settings = _settings()
    settings["paths"] = {**settings["paths"], "knowledge": [cards]}
    settings["rag"] = {**settings["rag"], "index_dir": str(tmp_path / "rag")}
    folder = vector_index.build(settings, embed_model=MockEmbedding(embed_dim=8))
    assert vector_index.current_snapshot(settings) == folder
    info = vector_index.status(settings)
    assert info["chunks"] == 2 and info["dimension"] == 8 and info["stale_files"] == []
    retriever = vector_index.VectorRetriever(settings, embed_model=MockEmbedding(embed_dim=8))
    hashes = {"metrics.md": vector_index.file_hash(cards / "metrics.md")}
    hits = retriever.search("Qini", 2, hashes)
    assert {h[1] for h in hits} == {"Metrics > Qini", "Metrics > AUUC"}
    assert hits[0][4]["doc_type"] == "knowledge"
    assert retriever.search("Qini", 2, {"metrics.md": "changed"}) == []  # edited since the build
    assert retriever.index is None and info["serving"] == "numpy"  # the serving matrix, not LlamaIndex
    # A snapshot without the serving matrix (built before it existed) is searched through LlamaIndex,
    # with the same hits and scores.
    (folder / vector_index.MATRIX).rename(folder / "old.npy")
    legacy = vector_index.VectorRetriever(settings, embed_model=MockEmbedding(embed_dim=8))
    assert legacy.index is not None
    old = legacy.search("Qini", 2, hashes)  # MockEmbedding gives every text the same vector: all scores tie
    assert sorted((h[0], h[1], h[2], round(h[3], 5)) for h in old) == \
        sorted((h[0], h[1], h[2], round(h[3], 5)) for h in hits)


def test_vector_matrix_search_matches_a_brute_force_cosine_ranking(tmp_path):
    import numpy as np

    from app.llm import vector_index

    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(30, 16)).astype(np.float32)
    query = rng.normal(size=16).astype(np.float32)
    chunks = [vector_index.Chunk(f"c{i}", "a.md", f"S{i}", f"S{i}\n\nbody {i}",
                                 {"source_path": "a.md", "section": f"S{i}", "doc_type": "knowledge"})
              for i in range(30)]
    vector_index._write_matrix(tmp_path, chunks, {f"c{i}": vectors[i].tolist() for i in range(30)})
    (tmp_path / "corpus.json").write_text('{"files": {"a.md": "h"}, "dimension": 16}', encoding="utf-8")

    class Fixed:
        def get_query_embedding(self, text):
            return query.tolist()

    retriever = vector_index.VectorRetriever.__new__(vector_index.VectorRetriever)
    retriever.matrix, retriever.rows, retriever.info = vector_index._load_matrix(str(tmp_path))
    retriever.index, retriever.embed_model = None, Fixed()
    hits = retriever.search("q", 6, {"a.md": "h"})
    cosine = vectors @ query / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query))
    expected = np.argsort(-cosine)[:24]
    assert [h[1] for h in hits] == [f"S{i}" for i in expected]
    assert np.allclose([h[3] for h in hits], cosine[expected], atol=1e-5)
    assert hits[0][2] == f"body {expected[0]}"


def test_chunker_keeps_headings_and_repeats_table_headers():
    from app.llm.vector_index import chunk_markdown

    table = "| Metric | Meaning |\n| --- | --- |\n" + "\n".join(f"| m{i} | {'x' * 60} |" for i in range(40))
    pieces = chunk_markdown(f"# Doc\n\n## Metrics\n\nIntro:\n\n{table}\n\n### Detail\n\nText.\n", limit=600)
    assert all(section.startswith("Doc > Metrics") for section, _ in pieces)
    tables = [body for _, body in pieces if "| m" in body]
    assert len(tables) > 1 and all(body.splitlines()[0].startswith("| Metric") or
                                   body.splitlines()[0] == "Intro:" for body in tables)
    assert pieces[-1] == ("Doc > Metrics > Detail", "Text.")


# ---- entry points -----------------------------------------------------------------------------------------

def test_api_accepts_an_experiment_alone_and_streams_events(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app.api.main import app
    from app.core.config import reset_settings

    root = make_root(tmp_path)
    make_run(root, "run009")
    monkeypatch.setenv("UPLIFT_EXPERIMENTS", str(root))
    monkeypatch.setenv("UPLIFT_EXPLAIN_ENGINE", "graph")
    monkeypatch.setenv("UPLIFT_LLM_PLUGINS", "none")
    reset_settings()
    try:
        client = TestClient(app)
        response = client.post("/rounds/explain", json={"question": "Why didn't the run qualify for release?",
                                                        "experiment": EXPERIMENT})
        assert response.status_code == 200 and set(response.json()) == {"provider", "fallback", "answer", "citations"}
        assert "`run009`" in response.json()["answer"]
        with client.stream("POST", "/rounds/explain/stream", json={"question": "How does monitoring work?"}) as r:
            kinds = [line.split(":", 1)[1].strip() for line in r.iter_lines() if line.startswith("event:")]
        assert kinds[0] == "stage" and kinds[-1] == "complete" and "answer_delta" in kinds
    finally:
        reset_settings()


def test_aliases_add_the_spelled_out_term_to_the_query_only_for_whole_acronyms():
    from app.llm.rag import RagPlugin

    plugin = RagPlugin.__new__(RagPlugin)
    plugin.aliases = {"ITT": "intention-to-treat"}
    assert plugin.expand("What does ITT mean?") == "What does ITT mean? (intention-to-treat)"
    assert plugin.expand("ITT 是什么意思？") == "ITT 是什么意思？ (intention-to-treat)"
    assert plugin.expand("Is the WITTY plan live?") == "Is the WITTY plan live?"
    assert plugin.expand("ITT (intention-to-treat) vs per protocol") == "ITT (intention-to-treat) vs per protocol"
