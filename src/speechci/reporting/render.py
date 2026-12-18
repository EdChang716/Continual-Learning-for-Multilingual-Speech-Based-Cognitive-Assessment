"""Rebuild compact result tables and paired plots from computed estimates."""

import csv
import json
from pathlib import Path

import pandas as pd

from speechci.config import MODEL, OPT, READOUT, REPORT, digest
from speechci.plan import PRIMARY

LABELS = {
    "source": "Single language",
    "seq": "Sequential fine-tuning",
    "lwf": "LwF",
    "dfwf": "DFWF",
    "ewc": "Online EWC",
    "inflora": "InfLoRA",
    "sd_lora": "SD-LoRA",
    "e2_lora": "E²-LoRA",
    "ncm": "NCM",
    "ridge": "Ridge",
    "ranpac": "RanPAC",
    "weighted_ranpac": "Weighted RanPAC",
    "matched_ranpac": "RanPAC (matched)",
    "er": "ER",
    "derpp": "DER++",
    "smart": "Smart Replay",
    "vrex": "★-CL-VREX",
}
CORE = REPORT["core"]
COLORS = ["#254a70", "#b24c25", "#158172", "#71468d"]


def value(r):
    if pd.isna(r.half):
        return f"{r['mean']:.1f}"
    return f"{r['mean']:.1f} ± {r.half:.1f}"


def table(frame, keys):
    if frame.empty:
        return pd.DataFrame()
    work = frame.copy()
    work["value"] = work.apply(value, axis=1)
    return work.pivot(index=keys, columns="metric", values="value").reset_index().fillna("—")


def outcome_tables(df):
    typical = df.scope.eq("all") & df.policy.eq("native") & df.budget.isin([0, 10])
    drf = df.architecture.eq("drf")
    main = df[
        typical
        & drf
        & df.order.isin([PRIMARY, "EN", "ES", "ZH", "joint"])
        & ~df.method.eq("matched_ranpac")
    ]
    final = main[main.analysis.isin(["final", "single"])].copy()
    final = final[
        final.metric.isin(["EN_f1", "ES_f1", "ZH_f1", "single.f1", "equal_f1", "pooled_f1", "bwt"])
    ]
    one = final.metric == "single.f1"
    final.loc[one, "metric"] = final.loc[one, "order"] + "_f1"
    final["model"] = final.method.map(LABELS)
    final.loc[one, "model"] = final.loc[one, "order"] + " only"
    final.loc[final.order == "joint", "model"] = "Joint training"
    t = table(final, ["model", "n"])
    if not t.empty:
        sequence = ["EN only", "ES only", "ZH only", "Joint training"] + list(LABELS.values())[1:]
        t = (
            t.set_index("model")
            .reindex([name for name in sequence if name in set(t.model)])
            .reset_index()
        )
        yield (
            "main_performance",
            t[
                [
                    c
                    for c in [
                        "model",
                        "n",
                        "EN_f1",
                        "ES_f1",
                        "ZH_f1",
                        "equal_f1",
                        "pooled_f1",
                        "bwt",
                    ]
                    if c in t
                ]
            ],
        )
    for name, analyses in [
        ("final_by_order", ["final"]),
        ("single_language", ["single"]),
        ("zero_shot_fwt", ["zero_shot"]),
        ("language_by_stage", ["stages"]),
    ]:
        yield (
            name,
            table(
                df[typical & df.analysis.isin(analyses)], ["architecture", "order", "method", "n"]
            ),
        )
    for name, category in [
        ("target_adaptation", "arrival"),
        ("ad_retention", "ad_retention"),
        ("arrival_vs_single", "arrival_minus_single"),
    ]:
        rows = df[typical & df.analysis.eq(category)].copy()
        if rows.empty:
            continue
        parts = rows.metric.str.split(".", expand=True)
        rows["language"] = parts[1]
        rows["metric"] = parts[2]
        yield name, table(rows, ["architecture", "order", "method", "language", "n"])
    contrasts = [
        ("architecture_gap", "drf_minus_encoder"),
        ("weighting_control", "matched_weighting"),
        ("scope_gap", "scope_minus_all"),
        ("replay_gain", "minus_sequential"),
        ("budget_gap", "budget_minus_ten"),
        ("refresh_gain", "refreshed_minus_stale"),
        ("refresh_vs_frozen", "refreshed_minus_frozen"),
        ("mandarin_timing", "mandarin_last_minus_second"),
        ("order_comparison", "order_minus_primary"),
        ("mandarin_seq_vs_derpp", "sequential_minus_derpp"),
        ("weighted_vs_standard", "weighted_minus_ranpac"),
    ]
    for name, analysis in contrasts:
        yield (
            name,
            table(
                df[df.analysis.eq(analysis)],
                ["architecture", "order", "method", "scope", "budget", "n"],
            ),
        )
    results = df[drf & df.order.eq(PRIMARY) & df.analysis.eq("final")]
    yield (
        "replay_budget",
        table(
            results[results.method.isin(REPORT["budget_methods"]) & results.scope.eq("all")],
            ["method", "budget", "n"],
        ),
    )
    yield (
        "update_scope",
        table(
            results[results.method.isin(REPORT["scope_methods"]) & results.budget.isin([0, 10])],
            ["method", "scope", "n"],
        ),
    )
    yield (
        "representation_update",
        table(
            results[results.method.isin(REPORT["drift_readouts"])],
            ["method", "scope", "policy", "n"],
        ),
    )


def charts(df, dest, tag):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    generated = []

    def finish(fig, name):
        fig.text(0.02, 0.015, tag, color="#4c5a69", fontsize=9)
        fig.savefig(dest / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)
        generated.append(name)

    main = df[
        df.method.isin(CORE) & df.scope.eq("all") & df.policy.eq("native") & df.budget.isin([0, 10])
    ]
    retention = main[
        main.order.eq(PRIMARY) & main.architecture.eq("drf") & main.analysis.eq("ad_retention")
    ]
    if not retention.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
        fig.subplots_adjust(bottom=0.24, top=0.80, wspace=0.09)
        methods = [x for x in CORE if x in set(retention.method)]
        for ax, lang, title in zip(axes, ["EN", "ES"], ["English", "Spanish"]):
            for i, (state, color) in enumerate([("before", "#274c77"), ("after", "#da7a37")]):
                key = f"mandarin_update.{lang}.ad_f1_{state}"
                values = retention[retention.metric.eq(key)].set_index("method").loc[methods]
                ax.bar(
                    np.arange(len(methods)) + (i - 0.5) * 0.36,
                    values["mean"],
                    0.34,
                    color=color,
                    yerr=values.half.astype(float).fillna(0),
                    capsize=3,
                    label=state.title(),
                    error_kw={"lw": 1.2},
                )
            ax.set_xticks(
                range(len(methods)),
                [
                    LABELS[m].replace(" fine-tuning", " FT").replace("Weighted ", "Weighted\n")
                    for m in methods
                ],
                fontsize=9,
            )
            ax.set_title(title, loc="left", fontweight="bold")
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("AD F1 (%)")
        fig.suptitle(
            "AD detection before and after the Mandarin update", x=0.12, ha="left", weight="bold"
        )
        fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper right", frameon=False)
        finish(fig, "ad_f1")
    pairs = main[main.analysis.eq("drf_minus_encoder")]
    if not pairs.empty:
        groups = [
            (o, m)
            for o in REPORT["orders"]
            for m in CORE
            if ((pairs.order == o) & (pairs.method == m)).any()
        ]
        fig, axes = plt.subplots(1, 2, figsize=(11, 2.5 + len(groups) * 0.34), sharey=True)
        fig.subplots_adjust(left=0.31, bottom=0.17, top=0.83, wspace=0.14)
        for i, (ax, metric, title) in enumerate(
            zip(
                axes,
                ["zero_shot_fwt", "equal_f1"],
                ["A   Zero-shot FWT", "B   Final equal-language F1"],
            )
        ):
            ax.set_title(title, loc="left", weight="bold")
            ax.axvline(0, color="#656e76", ls="--", lw=1)
            for y, (order, method) in enumerate(groups):
                r = pairs[
                    (pairs.method == method) & (pairs.order == order) & (pairs.metric == metric)
                ].iloc[0]
                ax.errorbar(
                    r["mean"],
                    y,
                    xerr=None if pd.isna(r.half) else r.half,
                    fmt="o",
                    ms=5,
                    lw=1.6,
                    capsize=3,
                    color=COLORS[CORE.index(method)],
                )
                if y and groups[y - 1][0] != order:
                    ax.axhline(y - 0.5, color="#c9cfd3", lw=1)
            ax.set_xlabel("Whisper-DRF minus encoder-only (pp)")
            ax.set_yticks(
                range(len(groups)),
                [o.replace("-", " → ") + "     " + LABELS[m] for o, m in groups],
                fontsize=9,
            )
            ax.grid(axis="x", alpha=0.15)
        axes[0].invert_yaxis()
        fig.suptitle("Paired differences by training order", weight="bold", x=0.31, ha="left")
        finish(fig, "architecture")
    return generated


def render(root):
    obj = json.loads((root / "aggregate.json").read_text())
    if obj["evaluation_digest"] != digest(root / "evaluation.json"):
        raise ValueError("Evaluation changed. Run aggregate before report.")
    dest = Path(root) / "report"
    dest.mkdir(exist_ok=True)
    df = pd.DataFrame(obj["estimates"])
    df.drop(columns="by_seed").to_csv(dest / "estimates.csv", index=False)
    counts = sorted(set(df.n))
    tag = "Synthetic CPU check" if obj["profile"] == "tiny" else "Exploratory participant scores"
    tag += f"   •   {obj['origin']}   •   {obj['runs']} runs   •   "
    tag += "One seed, no interval" if counts == [1] else "Nominal 95% t intervals where n > 1"
    tables = {name: x for name, x in outcome_tables(df) if not x.empty}
    if "replay_budget" in tables and obj.get("training_participants"):
        counts = obj["training_participants"]
        budget = tables["replay_budget"]
        budget["before_ES"] = (counts["EN"] * budget.budget / 100 + 0.5).astype(int)
        budget["before_ZH"] = budget["before_ES"] + (
            counts["ES"] * budget.budget / 100 + 0.5
        ).astype(int)
    if obj.get("cohort_counts"):
        tables["cohort_counts"] = pd.DataFrame(obj["cohort_counts"])
    if obj.get("training_participants"):
        admissions = []
        for order in REPORT["orders"]:
            first, second, last = order.split("-")
            a, b = [int(obj["training_participants"][k] * 0.1 + 0.5) for k in (first, second)]
            admissions.append(
                dict(order=order, budget_percent=10, before_stage1=a, before_stage2=a + b)
            )
        tables["planned_memory"] = pd.DataFrame(admissions)
    for name, x in tables.items():
        x.to_csv(dest / f"{name}.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    plots = charts(df, dest, tag)
    doc = [
        "# SpeechCI results",
        tag,
        "Scores are percentages. Changes are percentage points. The n column counts seeds. "
        "Each nominal interval uses the sample SD across seeds on the same participants. "
        "Historical test-informed selection limits interpretation.",
        "Mandarin-only uses HC and MCI. All continual models keep AD available. "
        "Refreshed statistics use all earlier training data.",
        f"The analysis skipped {len(obj['skipped_unpaired'])} unmatched contrasts. The aggregate JSON lists them.",
    ]
    if "main_performance" in tables:
        x = tables["main_performance"]
        doc.extend(
            [
                "## Final performance in EN → ES → ZH",
                " | ".join(x.columns)
                + "\n"
                + " | ".join(["---"] * len(x.columns))
                + "\n"
                + "\n".join(
                    " | ".join(map(str, row)) for row in x.itertuples(index=False, name=None)
                ),
            ]
        )
    for name in plots:
        doc.append(f"![{name.replace('_', ' ')}]({name}.svg)")
    doc.extend(
        [
            "## Tables",
            "\n".join(f"- [{name.replace('_', ' ')}]({name}.csv)" for name in tables),
            "[All estimates with bounds and comparators](estimates.csv)",
        ]
    )
    (dest / "README.md").write_text("\n\n".join(doc) + "\n")
    (dest / "settings.json").write_text(
        json.dumps(
            dict(
                model=MODEL,
                optimization=OPT,
                readouts=READOUT,
                description="Reference recipes. See run identities for effective training settings.",
            ),
            indent=2,
        )
        + "\n"
    )
    return {"tables": len(tables), "figures": len(plots)}
