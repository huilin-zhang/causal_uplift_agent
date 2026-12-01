"""LLM-layer plugins: RAG retrieval, turning plugins off, and custom plugins."""

import copy

import pytest

from app.agents import explain
from app.core.config import get_settings, reset_settings
from app.llm.plugins import Passage, load_plugins, register_plugin
from app.services.knowledge import KnowledgeBase


def _settings(plugins):
    settings = copy.deepcopy(get_settings())
    settings["llm"] = {"plugins": plugins}
    return settings


@pytest.mark.knowledge
@pytest.mark.parametrize("question, source, section", [
    ("Explain the Qini coefficient", "evaluation_metrics.md", "Qini curve and coefficient"),
    ("Why not target the customers with the highest churn risk?", "targeting_policy.md", "Why not rank by risk"),
    ("什么是满减券?", "coupon_economics.md", "Threshold coupon (满减券)"),
])
def test_rag_plugin_returns_the_matching_section_first(question, source, section):
    passages = load_plugins(_settings(["rag"])).retrieve(question, k=3)
    assert passages[0].citation.endswith(f"{source} > {section}")
    assert passages[0].citation.startswith("docs/") and passages[0].plugin == "rag"


@pytest.mark.knowledge
def test_rag_plugin_finds_x_learner_in_top_three():
    passages = load_plugins(_settings(["rag"])).retrieve("How does the X-learner work?", k=3)
    assert any(p.citation.endswith("uplift_learners.md > X-learner") for p in passages)


@pytest.mark.knowledge
def test_instruction_files_are_not_indexed():
    kb = KnowledgeBase(get_settings()["paths"]["knowledge"][0])
    assert kb.chunks and not any(source.endswith("AGENTS.md") for source, _, _ in kb.chunks)


def test_explainer_skips_retrieval_when_plugins_are_off(monkeypatch, tmp_path):
    monkeypatch.setattr(explain, "get_settings", lambda: _settings([]))
    out = explain.explain(tmp_path, "Explain Qini")
    assert out["citations"] == [] and out["answer"] == "No matching evidence was found."


def test_explainer_uses_any_registered_plugin(monkeypatch, tmp_path):
    class Fixed:
        name = "fixed"

        def __init__(self, settings):
            pass

        def retrieve(self, query, k):
            return [Passage(text="Fixed passage.", citation="fixed > one", score=1.0, plugin=self.name)]

    register_plugin("fixed", Fixed)
    monkeypatch.setattr(explain, "get_settings", lambda: _settings(["fixed"]))
    out = explain.explain(tmp_path, "anything")
    assert out["citations"] == ["fixed > one"] and "Fixed passage." in out["answer"]


@pytest.mark.knowledge
def test_broken_or_unknown_plugin_does_not_stop_retrieval():
    class Broken:
        name = "broken"

        def __init__(self, settings):
            pass

        def retrieve(self, query, k):
            raise RuntimeError("index offline")

    register_plugin("broken", Broken)
    plugins = load_plugins(_settings(["broken", "no_such_plugin", "rag"]))
    assert plugins.names == ["broken", "rag"]
    assert plugins.retrieve("Explain the Qini coefficient", k=2)


def test_env_variable_turns_plugins_off(monkeypatch):
    monkeypatch.setenv("UPLIFT_LLM_PLUGINS", "none")
    reset_settings()
    try:
        assert load_plugins(get_settings()).names == []
    finally:
        monkeypatch.delenv("UPLIFT_LLM_PLUGINS")
        reset_settings()


def test_empty_env_variable_keeps_rag_on(monkeypatch):
    """Docker Compose passes blank variables as empty strings; that must not turn RAG off."""
    monkeypatch.setenv("UPLIFT_LLM_PLUGINS", "")
    reset_settings()
    try:
        assert load_plugins(get_settings()).names == ["rag"]
    finally:
        monkeypatch.delenv("UPLIFT_LLM_PLUGINS")
        reset_settings()
