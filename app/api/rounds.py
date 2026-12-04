"""Read the experiment registry, explain evidence, and preview cohort decisions."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from app.agents.explain import explain
from app.agents.ml_workflow import experiments_root, registry, score_release
from app.agents.record import active_release, list_releases, read_json, release_folder, verify
from app.core.config import get_settings

router = APIRouter(prefix="/rounds", tags=["Rounds"])


class ExplainRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    experiment: str | None = None
    release: str | None = None


class CohortRequest(BaseModel):
    cutoff: str
    rows: list[dict] = Field(min_length=1, max_length=50_000)
    release: str | None = None


def _folder(experiment: str, release: str):
    try:
        path = release_folder(experiments_root(), experiment, release)
    except ValueError as exc:
        raise HTTPException(404, "Round not found.") from exc
    if not (path / "manifest.json").is_file():
        raise HTTPException(404, "Round not found.")
    return path


def _record_artifact(experiment: str, release: str, name: str):
    path = _folder(experiment, release)
    try:
        verify(path, (name,))
    except (ValueError, OSError, KeyError) as exc:
        raise HTTPException(409, "Round evidence failed verification.") from exc
    return path / name


@router.get("")
def experiments():
    root = experiments_root()
    return {"experiments": [{"id": key, "name": spec.name, "simulation": spec.simulation,
                             "primary": spec.primary, "releases": [p.name for p in list_releases(root, key)],
                             "active_release": active_release(root, key)}
                            for key, spec in registry().items()]}


def _graph() -> bool:
    return get_settings().get("explain", {}).get("engine") == "graph"


@router.post("/explain")
def explain_round(req: ExplainRequest):
    """Answer a question. With the graph engine, an experiment alone means its newest run, and a run alone is
    looked up among the registered experiments (the same rules as the CLI and the web app)."""
    if not _graph() and (req.experiment is None) != (req.release is None):
        raise HTTPException(422, "Provide both experiment and release to explain a specific round.")
    path = _folder(req.experiment, req.release) if req.experiment and req.release else None
    try:
        if path is not None or not _graph():
            return explain(experiments_root(), req.question, folder=path)
        return explain(experiments_root(), req.question, experiment=req.experiment, release=req.release,
                       source="request" if req.experiment or req.release else None)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/explain/stream", response_class=EventSourceResponse)
def explain_round_stream(req: ExplainRequest):
    """Server-sent events: stage (progress, repeated with elapsed seconds while a step waits), answer_delta
    (verified text), reset (discard the text so far), then exactly one complete (the full result, with
    page_links and the resolved scope) or error event."""
    if req.experiment and req.release:
        _folder(req.experiment, req.release)
    from app.agents.explain_graph import explain_events

    events = explain_events(experiments_root(), req.question, experiment=req.experiment, release=req.release,
                            source="request" if req.experiment or req.release else None)
    for event in events:
        yield ServerSentEvent(data=event, event=event["type"])


@router.post("/{experiment}/score")
def score_round(experiment: str, req: CohortRequest):
    if experiment not in registry():
        raise HTTPException(404, "Experiment not registered.")
    release = req.release or active_release(experiments_root(), experiment)
    if release is None:
        raise HTTPException(409, "No active release. Specify an explicit release for preview scoring.")
    try:
        result = score_release(_folder(experiment, release), req.rows, pd.Timestamp(req.cutoff))
    except FileNotFoundError as exc:
        raise HTTPException(409, "The release has no verified model.") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return {**result, "preview": req.release is not None}


@router.get("/{experiment}/{release}")
def round_record(experiment: str, release: str):
    return read_json(_record_artifact(experiment, release, "round.json"))


@router.get("/{experiment}/{release}/report", response_class=PlainTextResponse)
def round_report(experiment: str, release: str):
    return _record_artifact(experiment, release, "report.md").read_text(encoding="utf-8")
