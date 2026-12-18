"""Actual CPU optimization and restarts with both Whisper branches."""

import json

import pandas as pd
import pytest
import torch

from speechci.config import digest
from speechci.evaluation.evaluate import evaluate
from speechci.plan import plan
from speechci.reporting.aggregate import aggregate
from speechci.reporting.render import render
from speechci.training.run import train
from speechci.training.state import load


def test_full_matrix(toy, tmp_path):
    out = tmp_path / "runs"
    jobs = plan("report", [7])
    train(out, toy, jobs, "cpu")
    assert evaluate(out, toy) == 77
    summary = aggregate(out)
    assert not summary["full_matrix"] and not summary["skipped_unpaired"]
    with pytest.raises(ValueError):
        aggregate(out, require_report=True)
    result = render(out)
    assert result["figures"] == 2
    assert len(pd.read_csv(out / "report/main_performance.csv")) == 19
    assert len(pd.read_csv(out / "report/architecture_gap.csv")) == 20
    primary = next(j for j in jobs if j.method == "seq" and j.architecture == "drf")
    source = out / primary.parent.key / "stage0"
    for j in jobs:
        path = out / j.key
        receipt = json.loads((path / "complete.json").read_text())
        if j.method == "source":
            continue
        if j.parent == primary.parent:
            assert receipt["source_checkpoint"] == digest(source / "checkpoint.pt")
            if not j.analytic:
                assert digest(path / "stage0/test.csv") == digest(source / "test.csv")
        info = json.loads((path / "stage2/stage.json").read_text())
        if j.analytic:
            assert len(info["encoded_train"]) == (3 if j.policy == "refreshed" else 1)
        else:
            assert info["selection"]["updates"] > 0
        if j.method == "derpp":
            a = load(path / "stage0/checkpoint.pt")["aux"]["targets"]
            b = load(path / "stage1/checkpoint.pt")["aux"]["targets"]
            assert len(b) > len(a) > 0 and all(torch.equal(v, b[k]) for k, v in a.items())
    # Completed work is verified and reused.
    modified = (source / "checkpoint.pt").stat().st_mtime_ns
    train(out, toy, [primary.parent], "cpu")
    assert modified == (source / "checkpoint.pt").stat().st_mtime_ns
    (source / "test.csv").write_text("incomplete")
    with pytest.raises(ValueError, match="Damaged"):
        train(out, toy, [primary.parent], "cpu")


def test_epoch_and_stage_recovery(toy, tmp_path, monkeypatch):
    from speechci.training import fit, run

    jobs = plan("main", [3], ["derpp"])
    baseline = tmp_path / "continuous"
    resumed = tmp_path / "resumed"
    original = run.recipe
    monkeypatch.setattr(run, "recipe", lambda *args: original(*args) | {"epochs": 2})
    train(baseline, toy, jobs, "cpu")
    write = fit.save

    def interrupt(path, payload):
        write(path, payload)
        if path.parent.name == "stage2":
            raise InterruptedError

    monkeypatch.setattr(fit, "save", interrupt)
    with pytest.raises(InterruptedError):
        train(resumed, toy, jobs, "cpu")
    monkeypatch.setattr(fit, "save", write)
    train(resumed, toy, jobs, "cpu")
    for i in range(3):
        rel = f"{jobs[-1].key}/stage{i}/test.csv"
        assert digest(resumed / rel) == digest(baseline / rel)


def test_legacy_cli(toy, tmp_path):
    out = tmp_path / "runs"
    jobs = plan("main", [9], ["seq"])
    train(out, toy, jobs, "cpu")
    j = jobs[-1]
    index = tmp_path / "index.csv"
    pd.DataFrame(
        [dict(key=j.key, stage=i, file=f"runs/{j.key}/stage{i}/test.csv") for i in range(3)]
    ).to_csv(index, index=False)
    assert evaluate(tmp_path / "rescore", toy, index) == 1
    assert evaluate(out, toy) == 2
    actual = json.loads((tmp_path / "rescore/evaluation.json").read_text())[0]
    archives = json.loads((out / "evaluation.json").read_text())
    assert actual["metrics"] == next(x for x in archives if x["job"]["method"] == "seq")["metrics"]
