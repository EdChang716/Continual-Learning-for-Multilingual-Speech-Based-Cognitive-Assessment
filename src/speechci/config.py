"""Installed recipes and value-based run identities."""

import hashlib
import json
import os
from importlib.resources import files
from pathlib import Path


def load(name):
    return json.loads(files("speechci.configs").joinpath(name + ".json").read_text())


DATA = load("data/v1")
REPORT = load("experiments/report")
MODEL = load("models/whisper")
OPT = load("methods/optimization")
READOUT = load("methods/readouts")
LANGUAGES = tuple(dict.fromkeys(DATA["languages"].values()))
SPLITS = tuple(DATA["manifest"])
CLASSES = DATA["classes"]


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def token(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def source_config(source, tiny):
    return MODEL["common"] | MODEL["sources"][source] | (MODEL["tiny"] if tiny else {})


def recipe(method, source, tiny):
    if method in READOUT:
        cfg = READOUT[method].copy()
        if tiny and "width" in cfg:
            cfg.update(width=24 if method == "ranpac" else 32, penalty=1.0)
        return cfg
    override = OPT["source"][source] if method == "source" else OPT[method]
    cfg = OPT["defaults"] | override
    if tiny:
        cfg.update(epochs=1, min_epochs=1, lr=0.002)
        if "rank" in cfg:
            cfg["rank"] = 2
    return cfg
