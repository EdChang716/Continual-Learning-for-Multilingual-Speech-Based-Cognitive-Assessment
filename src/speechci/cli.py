"""Local CLI. Only the explicit train command can construct a model."""

import argparse
import json
import os
import sys
from pathlib import Path

from speechci.config import REPORT, write_json
from speechci.plan import PROFILES, plan


def parser():
    p = argparse.ArgumentParser(prog="speechci", description=__doc__)
    actions = p.add_subparsers(dest="command", required=True)
    for action in ("fixture", "validate-data", "plan", "train", "evaluate", "aggregate", "report"):
        cmd = actions.add_parser(action)
        if action in ("fixture", "validate-data", "train", "evaluate"):
            cmd.add_argument(
                "--data-root",
                type=Path,
                default=None,
                help="v1 directory (default SPEECHCI_DATA_ROOT or data/)",
            )
        if action in ("validate-data", "train", "evaluate"):
            cmd.add_argument("--tiny", action="store_true", help="Use a generated fixture only")
        if action in ("train", "evaluate", "aggregate", "report"):
            cmd.add_argument("--out", type=Path, required=True, help="Private output directory")
        if action in ("plan", "train"):
            cmd.add_argument("--profile", choices=PROFILES, default="core")
            cmd.add_argument("--seeds", type=int, nargs="+", default=REPORT["seeds"])
            cmd.add_argument(
                "--methods", nargs="+", help="Filter method names before adding dependencies"
            )
            cmd.add_argument("--orders", nargs="+", choices=REPORT["orders"] + REPORT["references"])
        if action == "plan":
            cmd.add_argument("--save", type=Path)
        if action == "train":
            cmd.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
            cmd.add_argument(
                "--execute", action="store_true", help="Required for real-data training"
            )
            cmd.add_argument(
                "--allow-history",
                action="store_true",
                help="Permit full historical TRAIN diagnostics",
            )
        if action == "validate-data":
            cmd.add_argument("--csv-only", action="store_true")
        if action == "aggregate":
            cmd.add_argument(
                "--require-report",
                action="store_true",
                help="Require the complete five-seed v1 matrix",
            )
        if action == "evaluate":
            cmd.add_argument(
                "--index", type=Path, help="Legacy segment CSV index (no model or features needed)"
            )
    return p


def run(a):
    cmd = a.command
    if cmd in ("train", "plan"):
        jobs = plan(a.profile, a.seeds, a.methods, a.orders)
        if cmd == "plan":
            obj = dict(
                count=len(jobs), seeds=a.seeds, profile=a.profile, jobs=[j.describe() for j in jobs]
            )
            if a.save:
                write_json(a.save, obj)
                return {"jobs": len(jobs)}
            return obj
        if not a.tiny and not a.execute:
            raise ValueError("Use plan for a dry run. Real training requires --execute.")
        if not a.tiny and not a.allow_history and any(j.policy == "refreshed" for j in jobs):
            raise ValueError(
                "Refreshed diagnostics require --allow-history and permission to use all prior TRAIN rows."
            )
    if cmd == "fixture":
        from speechci.data.fixture import generate

        generate(a.data_root or Path("private/fixture"))
        return {"fixture": "created"}
    if cmd in ("train", "validate-data", "evaluate"):
        from speechci.data.manifest import inspect

        root = a.data_root or Path(os.environ.get("SPEECHCI_DATA_ROOT", "data"))
        inv = inspect(
            root,
            tiny=a.tiny,
            features=cmd == "train" or (cmd == "validate-data" and not a.csv_only),
        )
        if cmd == "validate-data":
            return inv.summary
        if a.out.resolve().is_relative_to(root.resolve()):
            raise ValueError("Keep outputs outside the data directory.")
        if cmd == "train":
            from speechci.training.run import train

            train(a.out, inv, jobs, a.device)
            return {"completed": len(jobs)}
        from speechci.evaluation.evaluate import evaluate

        return {"evaluated": evaluate(a.out, inv, a.index)}
    if cmd == "aggregate":
        from speechci.reporting.aggregate import aggregate

        out = aggregate(a.out, a.require_report)
        return dict(
            runs=out["runs"],
            full_matrix=out["full_matrix"],
            skipped_unpaired=len(out["skipped_unpaired"]),
        )
    from speechci.reporting.render import render

    return render(a.out)


def main():
    os.umask(0o077)
    args = parser().parse_args()
    try:
        result = run(args)
    except (FileNotFoundError, PermissionError, NotADirectoryError):
        print(
            "Missing or inaccessible input. Check the directory, requested stage and preceding command.",
            file=sys.stderr,
        )
        return 2
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0
