"""LLM layer plugins: optional sources of context for the language code.

The language code (the Explainer in app/agents/explainer.py) asks
`load_plugins(settings)` for context instead of reading files itself. RAG over docs/tech knowledge is the
built-in plugin. Code guide: section "LLM plugins" (sec:llm-plugins).
"""

from app.llm.plugins import ContextPlugin, Passage, PluginSet, RetrievalScope, load_plugins, register_plugin

__all__ = ["ContextPlugin", "Passage", "PluginSet", "RetrievalScope", "load_plugins", "register_plugin"]
