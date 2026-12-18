"""Run the README workflow on synthetic data only. Safe to repeat."""

import argparse
import os
import sys
from pathlib import Path

from speechci.cli import main


def smoke():
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("private/smoke"))
    p.add_argument("--matrix", action="store_true", help="Exercise all 77 recipes for one seed")
    args = p.parse_args()
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )

    def call(*cmd):
        print("speechci", *cmd, flush=True)
        sys.argv = ["speechci", *cmd]
        if main():
            raise SystemExit(1)

    root = args.work / "fixture"
    data = ["--tiny", "--data-root", str(root)]
    out = ["--out", str(args.work / "runs")]
    selection = ["--profile", "report" if args.matrix else "core", "--seeds", "7"]
    if not (root / ".speechci-fixture").is_file():
        call("fixture", "--data-root", str(root))
    call("validate-data", *data)
    call("plan", *selection, "--save", str(args.work / "plan.json"))
    call("train", *data, *selection, *out)
    call("evaluate", *data, *out)
    call("aggregate", *out)
    call("report", *out)


if __name__ == "__main__":
    smoke()
