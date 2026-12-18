"""Participant metrics. Compute every contrast before rounding."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, roc_auc_score

from speechci.config import CLASSES, LANGUAGES
from speechci.data.manifest import read_csv, require


def attach(meta, probs):
    x = meta[["segment_key", "participant_key", "recording_id", "dataset", "lang", "label"]].copy()
    x[CLASSES[: probs.shape[1]]] = np.asarray(probs)
    return x


def people(x):
    probs = [c for c in CLASSES if c in x]
    groups = x.groupby("participant_key", sort=False)
    require(groups.label.nunique().max() == 1, "Conflicting participant labels.")
    merged = groups[["lang", "label"]].first()
    merged[probs] = groups[probs].mean()
    return merged


def choices(x):
    if "AD" not in x:
        return (x.MCI.to_numpy() >= 0.5).astype(int)
    return x[CLASSES].to_numpy().argmax(1)


def validation(frame, probs, unit):
    # Validation includes the union of predicted and true classes.
    x = attach(frame, probs)
    if unit == "participant":
        x = people(x)
    return float(f1_score(x.label, choices(x), average="macro", zero_division=0))


def score(x):
    truth = x.label.to_numpy()
    pred = choices(x)
    support = np.unique(truth)
    auc = [roc_auc_score(truth == c, x[CLASSES[c]]) for c in support if (truth != c).any()]
    out = {
        "n": len(x),
        "f1": float(100 * f1_score(truth, pred, labels=support, average="macro", zero_division=0)),
    }
    if auc:
        out["auc"] = float(100 * np.mean(auc))
    if 2 in support:
        for name, fn in (("ad_f1", f1_score), ("ad_recall", recall_score)):
            out[name] = float(100 * fn(truth == 2, pred == 2, zero_division=0))
    return out


def snapshot(segments):
    x = people(segments)
    out = {lang: score(sub) for lang, sub in x.groupby("lang")}
    if set(out) == set(LANGUAGES):
        out["equal_f1"] = float(np.mean([out[k]["f1"] for k in LANGUAGES]))
        out["pooled"] = score(x)
    return out


def outcomes(job, stages):
    seq = job.stages
    require(len(seq) == len(stages), "Incomplete stage sequence.")
    if job.method == "source" and job.source != "joint":
        return {"single": stages[0][job.source]}
    final = stages[-1]
    result = {
        "equal_f1": final["equal_f1"],
        "pooled_f1": final["pooled"]["f1"],
        "pooled_auc": final["pooled"]["auc"],
        **{f"{k}_f1": final[k]["f1"] for k in LANGUAGES},
    }
    if job.method == "source":
        return result
    result["bwt"] = sum(final[k]["f1"] - stages[i][k]["f1"] for i, k in enumerate(seq[:2])) / 2
    last = seq[-1]
    result["zero_shot_fwt"] = stages[1][last]["f1"] - stages[0][last]["f1"]
    result["arrival"] = {}
    for i, lang in enumerate(seq[1:], 1):
        before = stages[i - 1][lang]
        after = stages[i][lang]
        result["arrival"][lang] = dict(
            before=before["f1"],
            after=after["f1"],
            gain=after["f1"] - before["f1"],
            auc=after["auc"],
        )
    i = seq.index("ZH")
    result["mandarin_update"] = {}
    for lang in seq[:i]:
        row = {}
        for k in ("ad_f1", "ad_recall"):
            a, b = stages[i - 1][lang][k], stages[i][lang][k]
            row.update({k + "_before": a, k + "_after": b, k + "_change": b - a})
        result["mandarin_update"][lang] = row
    return result


def read_predictions(path, test, job):
    """Join by canonical segment identity. Never accept supplied hard decisions."""
    rows = read_csv(path)
    binary = job.method == "source" and job.source == "ZH"
    if binary and "C" in rows and "HC" not in rows:
        rows = rows.rename(columns={"C": "HC"})
    cols = CLASSES[:2] if binary else CLASSES
    require(
        set(cols) <= set(rows) and ("AD" in rows) != binary,
        "Expected per-class segment probabilities.",
    )
    if "segment_key" not in rows:
        field = "segment_id" if "segment_id" in rows else "id"
        require(field in rows, "Need segment_key, segment_id or id.")
        keys = test.set_index("segment_id").segment_key
        rows["segment_key"] = rows[field].map(keys)
    if job.method == "source" and job.source in LANGUAGES and (binary or len(rows) != len(test)):
        test = test[test.lang == job.source]
    require(
        not rows.segment_key.duplicated().any() and set(rows.segment_key) == set(test.segment_key),
        "Duplicate, missing or unexpected TEST segments.",
    )
    ordered = rows.set_index("segment_key").loc[test.segment_key].reset_index(drop=True)
    for key in [
        "dataset",
        "label",
        "recording_id",
        "participant_key",
        "subject_id",
        "subgroup",
        "segment_id",
        "id",
        "lang",
    ]:
        if key in ordered:
            ref = test["segment_id" if key == "id" else key].astype(str)
            require(
                np.array_equal(ordered[key].to_numpy(), ref.to_numpy()),
                f"TEST identity mismatch in {key}.",
            )
    vals = ordered[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    require(
        np.isfinite(vals).all()
        and (vals >= 0).all()
        and (vals <= 1).all()
        and np.allclose(vals.sum(1), 1, rtol=0, atol=1e-5),
        "Invalid probabilities.",
    )
    return attach(test, vals)
