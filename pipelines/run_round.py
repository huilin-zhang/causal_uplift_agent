"""Run, verify, or explicitly switch an experiment release."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from app.rounds.evidence import change_release, list_releases, read_json, verify
from app.rounds.runner import adapter_for, registry, release_root, run_round


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=release_root())
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    run = sub.add_parser("run")
    run.add_argument("experiment")
    run.add_argument("--release", required=True)
    run.add_argument("--first-at", required=True, help="ISO timestamp including timezone")
    run.add_argument("--mlflow", action="store_true")
    run.add_argument("--ci", action="store_true", help="Smaller simulated populations for integration tests")
    for name in ("verify", "promote", "rollback"):
        action = sub.add_parser(name)
        action.add_argument("experiment")
        action.add_argument("release")
        if name != "verify":
            action.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    experiments = registry()
    if args.command == "list":
        for key, spec in experiments.items():
            print(f"{key}  {spec.name}  ({len(list_releases(args.root, key))} releases)")
        return
    if args.experiment not in experiments:
        parser.error("Unknown experiment. Use list to see registered experiments.")
    if args.command == "run":
        spec = experiments[args.experiment]
        if args.ci and not spec.simulation:
            parser.error("Reduced populations apply only to simulation.")
        if args.ci:
            spec = spec.model_copy(update={"first_users": min(spec.first_users, 12_000), "bootstrap_reps": 100,
                                         "online": spec.online.model_copy(update={"users": min(spec.online.users, 12_000)})})
        location = run_round(spec, adapter_for(spec), args.root, args.release, pd.Timestamp(args.first_at),
                             enable_mlflow=args.mlflow)
        record = read_json(location / "round.json")
        print(f"{location / 'report.md'}  [{record['decision']}]")
        if record.get("blocked_reason"):
            parser.exit(1, record["blocked_reason"] + "\n")
    elif args.command == "verify":
        from app.rounds.evidence import checked

        manifest = verify(args.root / args.experiment / checked(args.release))
        print(f"Verified {manifest['release_id']}, {len(manifest['artifacts'])} artifacts.")
    else:
        print(change_release(args.root, args.experiment, args.release, args.reviewer, rollback=args.command == "rollback"))


if __name__ == "__main__":
    main()
