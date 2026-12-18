"""Local sequential runner. No remote launch, upload or test-driven selection."""

import gc
import json
import shutil
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import torch

from speechci.config import MODEL, digest, recipe, source_config, token, write_json
from speechci.data.manifest import require
from speechci.evaluation.metrics import attach
from speechci.methods.readouts import Readout
from speechci.models.whisper import Batches, Classifier, infer
from speechci.plan import PRIMARY, REPLAY

from .boundaries import Boundary
from .fit import Stage
from .state import deterministic, load, restore, rng, save, set_rng, slim


def verify_stage(folder):
    info = json.loads((folder / "stage.json").read_text())
    for name in ("test.csv", "checkpoint.pt"):
        require(
            (folder / name).is_file() and digest(folder / name) == info[name],
            "Damaged stage output.",
        )
    return info


def finish(folder, checkpoint, extra):
    save(folder / "checkpoint.pt", checkpoint)
    write_json(
        folder / "stage.json",
        extra | {f: digest(folder / f) for f in ("test.csv", "checkpoint.pt")},
    )
    (folder / "epoch.pt").unlink(missing_ok=True)


def predict(folder, frame, prob):
    require(torch.isfinite(prob).all(), "Nonfinite test probabilities.")
    attach(frame, prob.numpy()).to_csv(folder / "test.csv", index=False)


def selected(root, job, stage):
    if stage == 0 and job.method != "source":
        return selected(root, job.parent, 0)
    return root / job.key / f"stage{stage}" / "checkpoint.pt"


def neural(root, job, cfg, batches, start):
    inv = batches.inv
    model = Classifier(job.architecture, job.source, job.seed, inv.tiny).to(batches.device)
    boundary = Boundary(job, cfg, batches)
    if start:
        saved = load(root / job.key / f"stage{start - 1}" / "checkpoint.pt")
        boundary.rebuild(model, saved["aux"], start - 1)
        restore(model, saved["weights"])
        set_rng(saved["rng"])
        del saved
    for stage, lang in enumerate(job.stages):
        if stage < start:
            continue
        folder = root / job.key / f"stage{stage}"
        folder.mkdir(exist_ok=True)
        train = inv.rows("train", lang)
        extra = {"language": lang, "train_segments": len(train)}
        if job.method != "source" and stage == 0:
            parent = selected(root, job, 0)
            restore(model, load(parent)["weights"])
            shutil.copyfile(parent.with_name("test.csv"), folder / "test.csv")
            extra.update(shared_source=digest(parent))
        else:
            if job.method in REPLAY:
                extra.update(
                    memory_participants=boundary.memory.rows.participant_key.nunique(),
                    memory_segments=len(boundary.memory.rows),
                )
            boundary.open(model, stage, train)
            extra["selection"] = Stage(model, boundary, stage, train).fit(
                inv.rows("validation", lang), folder
            )
        if job.method != "source":
            boundary.close(model, stage, train)
        if "shared_source" not in extra:
            test = inv.rows("test", "ZH" if job.source == "ZH" else None)
            predict(folder, test, infer(model, batches, test, size=cfg["eval_batch"]))
        finish(
            folder,
            {"weights": slim(model), "aux": boundary.state(model), "rng": rng(batches.device)},
            extra,
        )


def analytical(root, job, cfg, batches, start):
    inv = batches.inv
    model = Classifier(job.architecture, job.source, job.seed, inv.tiny).to(batches.device)
    classifier = Readout(job.method, cfg, model.width, job.seed, inv.tiny)
    test = inv.rows("test")
    if start and job.policy != "refreshed":
        folder = root / job.key / f"stage{start - 1}"
        require(
            digest(folder / "stats.pt") == verify_stage(folder)["stats"],
            "Changed sufficient statistics.",
        )
        classifier.state = load(folder / "stats.pt")
    for i, lang in enumerate(job.stages):
        if i < start:
            continue
        folder = root / job.key / f"stage{i}"
        folder.mkdir(exist_ok=True)
        source = selected(root, job.parent, i if job.policy != "native" else 0)
        restore(model, load(source)["weights"]).eval().requires_grad_(False)
        languages = [lang]
        if job.policy == "refreshed":
            # Diagnostic only. Rebuild from every seen TRAIN language with the current extractor.
            classifier.state = {}
            languages = job.stages[: i + 1]
        for name in languages:
            frame = inv.rows("train", name)
            if job.architecture == "encoder" or job.order != PRIMARY or job.policy != "native":
                # The order extension extracted each TRAIN corpus separately. Batching
                # matters because the legacy decoder also pools padded positions.
                pieces = [part for _, part in frame.groupby("dataset", sort=False)]
                z = torch.cat([infer(model, batches, part, output="z") for part in pieces])
                frame = pd.concat(pieces, ignore_index=True)
            else:
                z = infer(model, batches, frame, output="z")
            classifier.update(z, frame)
        w = classifier.solve()
        probs = classifier.predict(infer(model, batches, test, output="z"), w)
        predict(folder, test, probs)
        extra = {
            "extractor": digest(source),
            "encoded_train": languages,
            "seen_segments": classifier.state["n"],
        }
        if i < 2 and job.policy != "refreshed":
            save(folder / "stats.pt", classifier.state)
            extra["stats"] = digest(folder / "stats.pt")
        finish(folder, dict(readout=w, projection_seed=job.seed + 1000003), extra)
        if i:
            (folder.parent / f"stage{i - 1}" / "stats.pt").unlink(missing_ok=True)


def train(root, inventory, jobs, device):
    require(not inventory.tiny or device == "cpu", "Tiny is CPU only.")
    deterministic(device)
    # Protect local artifacts from mixing profiles, input versions and incompatible code.
    package = Path(__file__).resolve().parents[1]
    code = token(
        {
            str(p.relative_to(package)): digest(p)
            for p in package.rglob("*.py")
            if p.parent.name in ("models", "methods", "training", "data")
        }
    )
    common = dict(
        profile=inventory.summary["profile"],
        device=device,
        code=code,
        versions={p: version(p) for p in ("torch", "transformers", "peft", "numpy", "pandas")},
        split_hash=inventory.summary["split_hash"],
        feature_hash=inventory.summary["feature_hash"],
    )
    for idx, job in enumerate(jobs, 1):
        cfg = recipe(job.method, job.source, inventory.tiny)
        directory = root / job.key
        directory.mkdir(exist_ok=True, parents=True)
        parent = digest(root / job.parent.key / "complete.json") if job.parent else None
        identity = common | dict(
            job=asdict(job),
            recipe=cfg,
            model=source_config(job.source, inventory.tiny),
            pretrained="synthetic" if inventory.tiny else MODEL["revision"],
            prompt=MODEL["prompt"] if job.architecture == "drf" else None,
            parent=parent,
            source_checkpoint=digest(selected(root, job, 0)) if job.parent else None,
        )
        lock = directory / "identity.json"
        if lock.exists():
            require(
                json.loads(lock.read_text()) == identity,
                "Changed inputs, code or configuration. Use a fresh output directory.",
            )
        else:
            require(not any(directory.iterdir()), "Unrecognized run directory.")
            write_json(lock, identity)
        reports = []
        for i in range(len(job.stages)):
            stage = directory / f"stage{i}"
            if not (stage / "stage.json").is_file():
                break
            reports.append(verify_stage(stage))
        start = len(reports)
        completed = directory / "complete.json"
        print(
            f"[{idx}/{len(jobs)}] {job.key} "
            + ("verified" if start == len(job.stages) else f"from stage {start}"),
            flush=True,
        )
        if start < len(job.stages):
            require(not completed.exists(), "Incomplete files in a completed run.")
            batches = Batches(inventory, job.architecture, device)
            run = analytical if job.analytic else neural
            run(root, job, cfg, batches, start)
            reports.extend(
                verify_stage(directory / f"stage{i}") for i in range(start, len(job.stages))
            )
            gc.collect()
        receipt = identity | dict(
            predictions=[s["test.csv"] for s in reports],
            checkpoints=[s["checkpoint.pt"] for s in reports],
        )
        if completed.exists():
            require(receipt == json.loads(completed.read_text()), "Run receipt mismatch.")
        else:
            write_json(completed, receipt)
