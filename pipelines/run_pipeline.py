"""One entry point for every experiment: create, render its plan, run, verify, ask, promote or roll back.

An experiment is a folder experiments/<experiment_id>/ with plan/plan.yaml. This script reads that plan,
runs the whole pipeline (ETL to Monitor), writes the run's data to experiments/<id>/data/<release>/ and
its reports to experiments/<id>/results/<release>/, and asks the LLM layer (Explain with RAG) questions
about an experiment or a run. Examples, from agent/:

    python -m pipelines.run_pipeline new my_experiment_01 --name "My experiment"
    python -m pipelines.run_pipeline render-plan coupon_30d_retention
    python -m pipelines.run_pipeline list
    python -m pipelines.run_pipeline run coupon_30d_retention
    python -m pipelines.run_pipeline verify coupon_30d_retention run-20261125T101500Z
    python -m pipelines.run_pipeline rebuild-reports coupon_30d_retention run004
    python -m pipelines.run_pipeline export-html coupon_30d_retention run004
    python -m pipelines.run_pipeline ask "Why was the decision hold?" --experiment coupon_30d_retention
    python -m pipelines.run_pipeline ask "How does monitoring work?" --stream
    python -m pipelines.run_pipeline rag-index build
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from app.agents.catalog import create_experiment
from app.agents.ml_workflow import adapter_for, experiments_root, registry, run_round
from app.agents.plan_doc import write_plan_doc
from app.agents.record import (
    active_release,
    change_release,
    data_folder,
    list_releases,
    read_json,
    release_folder,
    verify,
)
from app.core.logs import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=experiments_root(),
                        help="Experiments folder that receives data/ and results/ (default: experiments/)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="Registered experiments and their releases")
    new = sub.add_parser("new", help="Create an experiment folder from experiments/_template")
    new.add_argument("experiment", help="Experiment ID: lowercase letters, digits and underscores")
    new.add_argument("--name", required=True, help="Readable experiment name")
    render = sub.add_parser("render-plan", help="Write plan/plan.md from plan/plan.yaml")
    render.add_argument("experiment", nargs="?", help="Default: every registered experiment")
    render.add_argument("--check", action="store_true", help="Only report whether plan.md is up to date")
    run = sub.add_parser("run", help="Run the whole pipeline once for an experiment")
    run.add_argument("experiment")
    run.add_argument("--release", help="Release name (default: run-<UTC time>)")
    run.add_argument("--first-at", help="First assignment time, ISO with timezone "
                     "(default: local midnight of the plan's campaign_start_date)")
    run.add_argument("--mlflow", action="store_true")
    run.add_argument("--ci", action="store_true", help="Smaller simulated populations for integration tests")
    ask = sub.add_parser("ask", help="Ask the LLM layer (Explain with RAG) about an experiment or a release")
    ask.add_argument("question")
    ask.add_argument("--experiment", help="Explain one experiment; with --release, one of its runs")
    ask.add_argument("--release", help="Release to explain (default: the newest release of --experiment)")
    ask.add_argument("--stream", action="store_true", help="Print progress to stderr, then the full result")
    index = sub.add_parser("rag-index", help="Build or inspect the LlamaIndex vector snapshot used by RAG")
    index.add_argument("action", choices=("build", "status"))
    helps = {"rebuild-reports": "Rewrite a release's stage reports from its round.json (not for a promoted release)",
             "export-html": "Write results/<release>/exports/report.html, one file with every stage report"}
    for name in ("verify", "promote", "rollback", "rebuild-reports", "export-html"):
        action = sub.add_parser(name, help=helps.get(name))
        action.add_argument("experiment")
        action.add_argument("release")
        if name in ("promote", "rollback"):
            action.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    if args.command == "new":
        folder = create_experiment(args.root, args.experiment, args.name)
        write_plan_doc(registry(args.root)[args.experiment], args.root)
        print(f"Created {folder}. Edit plan/plan.yaml and data/simulator.py, then run render-plan.")
        return
    if args.command == "rag-index":
        _rag_index(args.action)
        return
    experiments = registry()
    if args.command == "list":
        for key, spec in experiments.items():
            releases = list_releases(args.root, key)
            print(f"{key}  {spec.name}  ({len(releases)} releases; active: {active_release(args.root, key) or 'none'})")
        return
    if args.experiment is not None and args.experiment not in experiments:
        parser.error("Unknown experiment. Use list to see registered experiments.")
    if args.command == "render-plan":
        stale = [key for key, spec in experiments.items() if args.experiment in (None, key)
                 and write_plan_doc(spec, args.root, check=args.check)]
        verb = "out of date" if args.check else "written"
        print(f"plan.md {verb}: {', '.join(stale) or 'none'}")
        if args.check and stale:
            parser.exit(1, "Run render-plan to update plan.md.\n")
    elif args.command == "run":
        _run(parser, args, experiments[args.experiment])
    elif args.command == "ask":
        _ask(parser, args)
    elif args.command == "verify":
        manifest = verify(release_folder(args.root, args.experiment, args.release))
        print(f"Verified {manifest['release_id']}: {len(manifest['artifacts'])} result files, "
              f"{len(manifest.get('data', {}))} data files.")
    elif args.command == "rebuild-reports":
        from app.agents.ml_workflow import rebuild_reports

        folder = rebuild_reports(args.root, args.experiment, args.release)
        print(f"Rebuilt the stage reports of {args.release}: {folder}")
        print(f"  previous files kept in: {folder.parent / ('.old-' + args.release)}")
    elif args.command == "export-html":
        from app.agents.report_html import export_html

        print(export_html(release_folder(args.root, args.experiment, args.release)))
    else:
        print(change_release(args.root, args.experiment, args.release, args.reviewer, rollback=args.command == "rollback"))


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace, spec) -> None:
    if args.ci and not spec.simulation:
        parser.error("Reduced populations apply only to simulation.")
    if args.ci:
        spec = spec.model_copy(update={"first_users": min(spec.first_users, 12_000), "bootstrap_reps": 100,
                                     "online": spec.online.model_copy(update={"users": min(spec.online.users, 12_000)})})
    first_at = pd.Timestamp(args.first_at) if args.first_at else spec.campaign_start_time
    if first_at is None:
        parser.error("Give --first-at, or set campaign_start_date and city_time_zone in plan.yaml.")
    release = args.release or f"run-{pd.Timestamp.now(tz='UTC'):%Y%m%dT%H%M%SZ}"
    location = run_round(spec, adapter_for(spec), args.root, release, first_at,
                         enable_mlflow=args.mlflow)
    record = read_json(location / "round.json")
    print(f"Release {release}  [{record['decision']}]")
    print(f"  results: {location}")
    print(f"  data:    {data_folder(location)}")
    print(f"  report:  {location / 'report.md'}")
    if record.get("blocked_reason"):
        parser.exit(1, record["blocked_reason"] + "\n")


def _rag_index(action: str) -> None:
    from app.core.config import get_settings
    from app.llm import vector_index

    settings = get_settings()
    if action == "build":
        folder = vector_index.build(settings)
        print(f"Published RAG snapshot {folder.name}")
    print(json.dumps(vector_index.status(settings), indent=2, ensure_ascii=False))


def _ask(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    import sys

    from app.agents.explain import explain
    from app.core.config import get_settings

    if get_settings().get("explain", {}).get("engine") == "graph":
        # The graph resolves the scope with the same rules as the API and the web app.
        source = "request" if args.experiment or args.release else None
        if args.stream:
            from app.agents.explain_graph import explain_events

            for event in explain_events(args.root, args.question, experiment=args.experiment,
                                        release=args.release, source=source):
                if event["type"] == "stage" and not event.get("elapsed"):
                    print(f"… {event['label']}", file=sys.stderr)
                elif event["type"] == "error":
                    parser.exit(1, event["message"] + "\n")
                elif event["type"] == "complete":
                    print(json.dumps(event["result"], indent=2, ensure_ascii=False))
            return
        try:
            result = explain(args.root, args.question, experiment=args.experiment, release=args.release,
                             source=source)
        except ValueError as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.release and not args.experiment:
        parser.error("--release needs --experiment.")
    folder = None
    if args.experiment:
        if args.release:
            folder = release_folder(args.root, args.experiment, args.release)
        else:
            releases = list_releases(args.root, args.experiment)
            folder = releases[0] if releases else None
    result = explain(args.root, args.question, folder=folder)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
