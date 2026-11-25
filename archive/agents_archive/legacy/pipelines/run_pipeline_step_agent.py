"""step_agent, removed from pipelines/run_pipeline.py when the campaign agent graph was archived."""

from typing import Any


def step_agent(cfg) -> dict[str, Any]:
    from app.agents.graph import run_agent

    state = run_agent("Plan this month's retention campaign.", budget=cfg["agent"]["default_budget"], settings=cfg)
    report = {k: state.get(k) for k in ("intent", "selection", "policy_summary", "review", "narrative")}
    _save_json(report, _reports(cfg) / "agent_report.json")
    return report
