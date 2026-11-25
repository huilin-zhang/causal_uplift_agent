"""Services the API builds once per process: settings, the database, and the champion scorer.

Moved here from the archived campaign agent graph (archive/agents_archive/state.py),
which also carried SQL, memory and retrieval services that only its nodes used.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from app.causal.scorer import UpliftScorer
from app.data.store import Store


@dataclass
class Deps:
    settings: dict[str, Any]
    store: Store
    scorer: UpliftScorer | None


def build_deps(settings: dict[str, Any]) -> Deps:
    from app.services.registry import load_champion

    store = Store(settings["paths"]["database"])
    try:
        scorer = load_champion(settings)
    except Exception as exc:  # no model trained yet; /health reports model_loaded = false
        logging.getLogger(__name__).warning("No uplift model could be loaded (%s: %s).",
                                            type(exc).__name__, exc)
        scorer = None
    return Deps(settings=settings, store=store, scorer=scorer)
