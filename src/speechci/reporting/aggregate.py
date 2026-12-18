"""Long-form estimates and within-seed contrasts with explicit comparators."""

import json
from dataclasses import replace
from math import sqrt
from statistics import mean, stdev

from scipy.stats import t

from speechci.config import REPORT, digest, write_json
from speechci.data.manifest import require
from speechci.plan import PRIMARY, Job, plan


def interval(values):
    vals = list(values.values())
    n = len(vals)
    m = mean(vals)
    sd = stdev(vals) if n > 1 else None
    half = float(t.ppf(0.975, n - 1)) * sd / sqrt(n) if sd is not None else None
    return dict(
        n=n,
        mean=m,
        sd=sd,
        half=half,
        low=None if half is None else m - half,
        high=None if half is None else m + half,
        by_seed=values,
    )


def paired(a, b):
    require(a.keys() == b.keys() and bool(a), "Unmatched seeds in a paired comparison.")
    return interval({k: a[k] - b[k] for k in a})


def flatten(values, prefix=""):
    for k, v in values.items():
        if isinstance(v, dict):
            yield from flatten(v, prefix + k + ".")
        elif k != "n":
            yield prefix + k, v


def group(job):
    return job.key.rsplit("/", 1)[0]


def aggregate(root, require_report=False):
    data = json.loads((root / "evaluation.json").read_text())
    require(
        len({(x["split_hash"], x["profile"], x["origin"]) for x in data}) == 1,
        "Mixed input cohorts, profiles or origins.",
    )
    by_job = {}
    keys = set()
    for row in data:
        j = Job(**row["job"])
        require(j.key not in keys, "Duplicate run.")
        keys.add(j.key)
        metrics = dict(flatten(row["metrics"]))
        for i, s in enumerate(row["stages"]):
            metrics.update(flatten(s, f"stage{i}."))
        by_job.setdefault(replace(j, seed=0), {})[j.seed] = metrics
    expected = {j.key for j in plan("report", REPORT["seeds"])}
    complete = keys == expected
    if require_report:
        require(
            complete and data[0]["profile"] == "report",
            "Report requires exactly the full five-seed matrix on v1.",
        )
    estimates = []
    skipped = []

    def series(j, metric):
        return {seed: vals[metric] for seed, vals in sorted(by_job[j].items())}

    def add(j, analysis, name, stats, reference=None):
        estimates.append(
            dict(
                analysis=analysis,
                architecture=j.architecture,
                order=j.order,
                method=j.method,
                scope=j.scope,
                budget=j.budget,
                policy=j.policy,
                metric=name,
                comparator=group(reference) if reference else "",
                **stats,
            )
        )

    def contrast(j, ref, analysis, names):
        if ref not in by_job:
            return
        if by_job[j].keys() != by_job[ref].keys():
            skipped.append([analysis, group(j), group(ref)])
            return
        for k in names:
            left, right = (k, k) if isinstance(k, str) else k
            add(j, analysis, left, paired(series(j, left), series(ref, right)), ref)

    for j, runs in by_job.items():
        fields = set(next(iter(runs.values())))
        require(all(set(x) == fields for x in runs.values()), "Inconsistent metrics across seeds.")
        for key in sorted(fields):
            analysis = "final"
            if key.startswith("stage"):
                analysis = "stages"
            elif key.startswith("arrival."):
                analysis = "arrival"
            elif key.startswith("mandarin_update."):
                analysis = "ad_retention"
            elif key == "zero_shot_fwt":
                analysis = "zero_shot"
            elif key.startswith("single."):
                analysis = "single"
            add(j, analysis, key, interval(series(j, key)))
        common = ["equal_f1", "pooled_f1", "pooled_auc"]
        seq = common + ["bwt", "zero_shot_fwt"]
        main = seq + ["EN_f1", "ES_f1", "ZH_f1"]
        if j.architecture == "drf":
            metrics = (
                seq
                if j.method != "source"
                else (common if j.order == "joint" else ["single.f1", "single.auc"])
            )
            contrast(j, replace(j, architecture="encoder"), "drf_minus_encoder", metrics)
        if j.method == "source":
            continue
        if j.policy == "refreshed":
            contrast(j, replace(j, policy="stale"), "refreshed_minus_stale", main)
            contrast(j, replace(j, scope="all", policy="native"), "refreshed_minus_frozen", main)
        if j.policy != "native":
            continue
        if j.scope != "all":
            contrast(j, replace(j, scope="all"), "scope_minus_all", main)
        if j.budget and j.budget != 10:
            contrast(j, replace(j, budget=10), "budget_minus_ten", main)
        if j.method == "weighted_ranpac":
            contrast(j, replace(j, method="matched_ranpac"), "matched_weighting", main)
            contrast(j, replace(j, method="ranpac"), "weighted_minus_ranpac", main)
        if j.method != "seq":
            contrast(j, replace(j, method="seq", budget=0), "minus_sequential", main)
        if j.method == "seq" and j.order == PRIMARY:
            contrast(
                j,
                replace(j, method="derpp", budget=10),
                "sequential_minus_derpp",
                ["arrival.ZH.before", "arrival.ZH.after"],
            )
        for target in j.stages[1:]:
            single = Job(0, "source", target, j.architecture)
            contrast(
                j,
                single,
                "arrival_minus_single",
                [(f"arrival.{target}.after", "single.f1"), (f"arrival.{target}.auc", "single.auc")],
            )
        if j.stages[-1] == "ZH" and j.method in REPORT["core"]:
            other = j.source + "-ZH-" + j.stages[1]
            contrast(
                j,
                replace(j, order=other),
                "mandarin_last_minus_second",
                ["arrival.ZH.after", "arrival.ZH.auc"],
            )
        if j.order != PRIMARY:
            contrast(j, replace(j, order=PRIMARY), "order_minus_primary", main)
    out = dict(
        evaluation_digest=digest(root / "evaluation.json"),
        cohort_counts=data[0].get("cohort_counts", []),
        training_participants=data[0].get("training_participants"),
        profile=data[0]["profile"],
        origin=data[0]["origin"],
        runs=len(keys),
        full_matrix=complete,
        skipped_unpaired=skipped,
        estimates=estimates,
    )
    write_json(root / "aggregate.json", out)
    return out
