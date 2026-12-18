"""Independent evaluation of local runs or explicitly indexed legacy exports."""

import json
from dataclasses import asdict
from pathlib import Path

from speechci.config import digest, write_json
from speechci.data.manifest import read_csv, require
from speechci.plan import Job, plan

from .metrics import outcomes, read_predictions, snapshot


def summarize(job, paths, inventory, origin):
    matrices = [snapshot(read_predictions(p, inventory.rows("test"), job)) for p in paths]
    return dict(
        job=asdict(job),
        profile=inventory.summary["profile"],
        origin=origin,
        training_participants=inventory.summary["splits"]["train"]["language_n"],
        split_hash=inventory.summary["split_hash"],
        predictions=[digest(p) for p in paths],
        stages=matrices,
        metrics=outcomes(job, matrices),
    )


def legacy(index, inventory):
    index = Path(index)
    table = read_csv(index)
    require(
        {"key", "stage", "file"} <= set(table) and len(table) > 0,
        "Archive index needs key,stage,file.",
    )
    for key, part in table.groupby("key"):
        try:
            seed = int(key.split("/")[-1][1:])
        except ValueError:
            raise ValueError("Invalid run key.") from None
        job = {j.key: j for j in plan("report", [seed])}.get(key)
        require(job is not None, "Archive key outside the experiment matrix.")
        rows = part.sort_values("stage")
        require(
            list(rows.stage) == list(map(str, range(len(job.stages)))),
            "Need exactly one file per stage.",
        )
        paths = [index.parent / p for p in rows.file]
        yield job, paths, "archive"


def local(root, inventory):
    for file in sorted(root.glob("*/*/*/s*/complete.json")):
        info = json.loads(file.read_text())
        job = Job(**info["job"])
        require(
            file.parent == root / job.key and info["split_hash"] == inventory.summary["split_hash"],
            "Run identity or data mismatch.",
        )
        paths = [file.parent / f"stage{i}" / "test.csv" for i in range(len(job.stages))]
        require(
            [digest(p) for p in paths] == info["predictions"],
            "Changed predictions. Check run integrity.",
        )
        yield job, paths, "trained"


def evaluate(root, inventory, index=None):
    records = []
    source = legacy(index, inventory) if index else local(root, inventory)
    for job, paths, origin in source:
        records.append(summarize(job, paths, inventory, origin))
    require(records, "No completed runs found.")
    counts = []
    for split, x in inventory.summary["splits"].items():
        for name, (hc, mci, ad, segments) in x["cohorts"].items():
            counts.append(
                dict(
                    split=split,
                    dataset=name,
                    HC=hc,
                    MCI=mci,
                    AD=ad,
                    participants=hc + mci + ad,
                    recordings=x["recordings"][name],
                    segments=segments,
                )
            )
    records[0]["cohort_counts"] = counts
    write_json(root / "evaluation.json", records)
    return len(records)
