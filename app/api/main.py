"""FastAPI service.

    uvicorn app.api.main:app --reload

/health answers that the service is up. The /rounds routes (app/api/rounds.py) list experiment
releases, read their reports, score customers with a release's model, and answer questions.
Code guide: section "API" (sec:api).
"""

from __future__ import annotations

from fastapi import FastAPI

from app.api.rounds import router as rounds_router
from app.core.config import get_settings
from app.core.logs import setup_logging

app = FastAPI(title="Growth Marketing Agents with Causal ML", version="0.3.0")
app.include_router(rounds_router)
setup_logging()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "provider": get_settings()["agent"]["provider"]}
