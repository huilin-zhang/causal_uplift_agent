"""Plugin registry for the LLM layer.

A context plugin turns a question into short cited passages. The LLM layer
never knows where passages come from, so retrieval can be turned off or
swapped by configuration:

    configs/base.yaml   llm.plugins: [rag]
    environment         UPLIFT_LLM_PLUGINS=rag   (or "none" to turn plugins off)

With no plugin enabled, `retrieve` returns an empty list and the callers fall
back to their facts-only answers. Code guide: section "LLM plugins"
(sec:llm-plugins).
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Passage:
    """One retrieved piece of text and where it came from."""

    text: str
    citation: str
    score: float
    plugin: str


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
