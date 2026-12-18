"""Participant admission, immutable boundary logits and replay schedules."""

from math import ceil, floor

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from speechci.data.manifest import require

from .smart import CONFIG, SmartScheduler


def retain(frame, seed, stage, pct):
    require(frame.split.eq("train").all(), "Replay accepts TRAIN only.")
    people = frame.drop_duplicates("participant_key")
    rng = np.random.default_rng(seed + stage)
    groups = list(people.groupby(["dataset", "subgroup"], sort=True))
    target = floor(len(people) * pct / 100 + 0.5)
    ideal = [target * len(gr) / len(people) for _, gr in groups]
    quota = [floor(n) for n in ideal]
    priority = sorted(range(len(groups)), key=lambda i: (quota[i] - ideal[i], str(groups[i][0])))
    for i in priority[: target - sum(quota)]:
        quota[i] += 1
    chosen = set()
    for (_, gr), k in zip(groups, quota):
        ids = gr.participant_key.to_numpy(copy=True)
        rng.shuffle(ids)
        chosen.update(ids[:k])
    require(len(chosen) == target > 0, "Insufficient TRAIN participants for this budget.")
    return frame[frame.participant_key.isin(chosen)].copy().assign(first_seen_stage=stage)


class Memory:
    def __init__(self, rows, logits=None):
        self.rows = rows.reset_index(drop=True)
        self.logits = {} if logits is None else logits

    def append(self, extra, logits=None):
        require(
            extra.split.eq("train").all()
            and not self.rows.participant_key.isin(extra.participant_key).any(),
            "Duplicate or non-TRAIN admission.",
        )
        if logits is not None:
            require(
                len(extra) == len(logits) and not extra.segment_key.isin(self.logits).any(),
                "Invalid boundary targets.",
            )
            self.logits.update(zip(extra.segment_key, logits.detach().cpu().clone()))
        self.rows = pd.concat([self.rows, extra], ignore_index=True)

    def target(self, rows, device):
        return torch.stack([self.logits[k] for k in rows.segment_key]).to(device)

    def hierarchical(self, rng):
        subset = self.rows
        for col in ("first_seen_stage", "label", "dataset", "participant_key", "recording_id"):
            subset = subset[subset[col] == rng.choice(sorted(subset[col].unique()))]
        return int(rng.choice(subset.index.to_numpy()))

    def pairs(self, frame, seed, epoch):
        rng = np.random.default_rng(seed + epoch)
        indices = rng.permutation(len(frame)).tolist()
        for i in range(0, len(frame), 3):
            yield frame.iloc[(indices * 3)[i : i + 3]], self.rows.iloc[[self.hierarchical(rng)]]

    def partitions(self, rng):
        for _, part in self.rows.groupby("first_seen_stage"):
            if len(part) > 3:
                part = part.iloc[sorted(rng.choice(len(part), size=3, replace=False))]
            yield part


class SmartStream:
    def __init__(self, frame, memory, seed, stage, cfg):
        self.current = frame
        self.old = memory.rows
        self.steps = ceil(len(frame) / 3)
        self.rng = np.random.default_rng([seed, 0x5A7, stage])
        self.pending = []
        self.sched = SmartScheduler(
            CONFIG | {"gamma": cfg["smart_gamma"], "delta_rho": cfg["delta_rho"]},
            self.steps * cfg["epochs"],
        )

    def draw(self, step, factor):
        self.sched.maybe_update(step, factor)
        k = self.sched.split(4, self.rng)
        indices = []
        while len(indices) < 4 - k:
            if not self.pending:
                self.pending = self.rng.permutation(len(self.current)).tolist()
            j = next(i for i, x in enumerate(self.pending) if x not in indices)
            self.pending[0], self.pending[j] = self.pending[j], self.pending[0]
            indices.append(self.pending.pop(0))
        mem = (
            sorted(self.rng.choice(len(self.old), size=min(k, len(self.old)), replace=False))
            if k
            else []
        )
        return self.current.iloc[indices], self.old.iloc[mem]

    def observe(self, model, lg, y, n):
        def grad(x, truth):
            if not len(x):
                return None
            params = list(model.cross_fusion_head[-1].parameters())
            gs = torch.autograd.grad(F.cross_entropy(x, truth), params, retain_graph=True)
            return torch.cat([g.detach().flatten() for g in gs])

        self.sched.observe(grad(lg[n:], y[n:]), grad(lg[:n], y[:n]))


def vrex_loss(logits, labels, targets, step, cfg):
    risks = torch.stack([F.cross_entropy(x, y) for x, y in zip(logits, labels)])
    erm = F.cross_entropy(torch.cat(logits), torch.cat(labels))
    penalty = risks.var(unbiased=False)
    align = torch.stack(
        [(x - z).square().sum(1).mean() for x, z in zip(logits[1:], targets)]
    ).mean()
    coefficient = cfg["risk_lambda"] if step >= cfg["anneal_updates"] else 1.0
    return erm + coefficient * penalty + cfg["alignment_beta"] * align
