"""Plugin registry for the LLM layer.

A context plugin turns a question into short cited passages. The LLM layer
never knows where passages come from, so retrieval can be turned off or
swapped by configuration:

    configs/base.yaml   llm.plugins: [rag]
    environment         UPLIFT_LLM_PLUGINS=rag   (or "none" to turn plugins off)

With no plugin enabled, `retrieve` returns an empty list and the callers fall
back to their facts-only answers. Code guide: section "LLM plugins"
(sec:llm-plugins).

`retrieve_scoped` takes a `RetrievalScope` (experiment, run, plan, document types). A plugin that
implements `retrieve_scoped` filters its own candidates; a plugin with only the two-argument `retrieve`
still works, but its passages carry no source metadata, so they are marked `scope: unscoped` and the
Explainer uses them only as general background.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Passage:
    """One retrieved piece of text and where it came from."""

    text: str
    citation: str
    score: float
    plugin: str
    # Where the text came from: source_path, section, doc_type (knowledge, plan, data_note, report, research),
    # and when they apply experiment_id, plan_id, release_id and evidence (simulation or observed).
    metadata: dict[str, str] = field(default_factory=dict, compare=False, hash=False)


@dataclass(frozen=True)
class RetrievalScope:
    """Which passages may answer a question. Empty fields do not filter."""

    doc_types: frozenset[str] = frozenset()
    experiment: str | None = None   # passages of another experiment are dropped
    release: str | None = None      # run reports of another run are dropped
    plan_id: str | None = None      # plan documents of another plan version are dropped

    def allows(self, metadata: dict[str, str]) -> bool:
        kind = metadata.get("doc_type")
        if kind is None:
            return False
        if self.doc_types and kind not in self.doc_types:
            return False
        experiment = metadata.get("experiment_id")
        if self.experiment and experiment and experiment != self.experiment:
            return False
        if kind == "report" and self.release and metadata.get("release_id") != self.release:
            return False
        if kind == "plan" and self.plan_id and metadata.get("plan_id") != self.plan_id:
            return False
        return True


class ContextPlugin(Protocol):
    name: str

    def retrieve(self, query: str, k: int) -> list[Passage]: ...


# Built-in plugins are imported only when enabled ("module:factory").
BUILTIN = {"rag": "app.llm.rag:RagPlugin"}
_EXTRA: dict[str, Callable[[dict[str, Any]], ContextPlugin]] = {}


def register_plugin(name: str, factory: Callable[[dict[str, Any]], ContextPlugin]) -> None:
    """Add a plugin. `factory(settings)` must return an object with `name` and `retrieve`."""
    _EXTRA[name] = factory


def _factory(name: str) -> Callable[[dict[str, Any]], ContextPlugin]:
    if name in _EXTRA:
        return _EXTRA[name]
    if name in BUILTIN:
        module, attr = BUILTIN[name].split(":")
        return getattr(importlib.import_module(module), attr)
    raise KeyError(f"Unknown LLM plugin '{name}'. Known: {sorted(BUILTIN.keys() | _EXTRA.keys())}")


class PluginSet:
    """The enabled plugins. Passages from several plugins are merged by score."""

    def __init__(self, plugins: list[ContextPlugin]):
        self.plugins = plugins

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.plugins]

    def retrieve(self, query: str, k: int = 3) -> list[Passage]:
        passages: list[Passage] = []
        for plugin in self.plugins:
            try:
                passages.extend(plugin.retrieve(query, k))
            except Exception as exc:  # one broken plugin must not stop the answer
                logger.warning("LLM plugin %s failed (%s: %s); skipping it.", plugin.name, type(exc).__name__, exc)
        return sorted(passages, key=lambda p: p.score, reverse=True)[:k]

    def retrieve_scoped(self, query: str, k: int, scope: RetrievalScope) -> list[Passage]:
        """Passages inside `scope`. Plugins without scope support add unscoped background passages."""
        scoped: list[Passage] = []
        background: list[Passage] = []
        for plugin in self.plugins:
            try:
                if hasattr(plugin, "retrieve_scoped"):
                    scoped.extend(plugin.retrieve_scoped(query, k, scope))
                else:
                    background.extend(Passage(p.text, p.citation, p.score, p.plugin, {"scope": "unscoped"})
                                      for p in plugin.retrieve(query, k))
            except Exception as exc:  # one broken plugin must not stop the answer
                logger.warning("LLM plugin %s failed (%s: %s); skipping it.", plugin.name, type(exc).__name__, exc)
        ranked = sorted(scoped, key=lambda p: p.score, reverse=True)[:k]
        return ranked + sorted(background, key=lambda p: p.score, reverse=True)[:max(0, k - len(ranked))]


def load_plugins(settings: dict[str, Any]) -> PluginSet:
    names = [n for n in settings.get("llm", {}).get("plugins", []) if n and n != "none"]
    plugins = []
    for name in dict.fromkeys(names):
        try:
            plugins.append(_factory(name)(settings))
        except Exception as exc:  # a typo or missing folder: answer without that plugin
            logger.warning("LLM plugin %s could not load (%s: %s); continuing without it.",
                           name, type(exc).__name__, exc)
    return PluginSet(plugins)
