"""Validation-selected neural training for one language or the pooled baseline."""

from copy import deepcopy

import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from speechci.data.manifest import require
from speechci.evaluation.metrics import validation
from speechci.methods import distillation, ewc
from speechci.methods import e2_lora as e2
from speechci.methods.memory import SmartStream, vrex_loss
from speechci.models.whisper import infer

from .boundaries import ADAPTERS, generator
from .state import load, restore, rng, save, set_rng, slim


def optimizer(model, cfg):
    if "head_lr_ratio" in cfg:
        params = [
            {"params": [g.e2_lora_A[-1] for g in model.e2_groups.values()]},
            {"params": model.e2_heads[-1].parameters(), "lr": cfg["lr"] * cfg["head_lr_ratio"]},
        ]
    else:
        params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])


class Stage:
    def __init__(self, model, boundary, stage, train):
        self.model = model
        self.b = boundary
        self.job = boundary.job
        self.cfg = cfg = boundary.cfg
        self.stage = stage
        self.train = train
        self.device = boundary.batches.device
        self.method = self.job.method
        self.teacher = None
        self.smart = None
        self.step = 0
        if self.method in ("lwf", "dfwf"):
            self.teacher = deepcopy(model).requires_grad_(False).eval()
        if self.method == "smart":
            self.smart = SmartStream(train, boundary.memory, self.job.seed, stage, cfg)
        n = model.cross_fusion_head[-1].out_features
        counts = torch.bincount(torch.tensor(train.label.tolist()), minlength=n)
        self.weights = (len(train) / (n * counts.float().clamp_min(1))).to(self.device)
        self.freq = train.label.value_counts(normalize=True).to_dict()
        self.opt = optimizer(model, cfg)
        self.schedule = torch.optim.lr_scheduler.StepLR(self.opt, cfg["step"], cfg["gamma"])

    def tasks(self, epoch):
        if self.method in ("er", "derpp"):
            yield from self.b.memory.pairs(self.train, self.job.seed, epoch)
        elif self.smart:
            factor = self.opt.param_groups[0]["lr"] / self.cfg["lr"]
            for _ in range(self.smart.steps):
                yield self.smart.draw(self.step, factor)
        else:
            loader = DataLoader(
                range(len(self.train)),
                batch_size=self.cfg["batch"],
                shuffle=True,
                generator=generator(self.job.seed + epoch),
            )
            for ids in loader:
                yield self.train.iloc[ids.tolist()], None

    def task_loss(self, x, t, y):
        cfg = self.cfg
        if self.method == "e2_lora":
            e2.set_teacher(self.model, True)
            with torch.no_grad():
                old = self.model(x, t)
            e2.set_teacher(self.model, False)
            scores = self.model(x, t)
            return F.cross_entropy(scores[:, -3:], y) + cfg["kd_weight"] * e2.kd_loss(
                scores[:, :-3], old[:, :-3], e2.CONFIG["T"]
            )
        scores, z = self.model(x, t, return_embedding=True)
        if cfg["loss"] == "focal":
            ce = F.cross_entropy(scores, y, reduction="none")
            return ((1 - (-ce).exp()).pow(cfg["focal_gamma"]) * ce).mean()
        loss = F.cross_entropy(
            scores, y, weight=self.weights if cfg["loss"] == "weighted_ce" else None
        )
        if self.teacher is not None:
            with torch.no_grad():
                old, old_z = self.teacher(x, t, return_embedding=True)
            loss = loss + cfg["kd_weight"] * distillation.lwf_loss(scores, old, cfg["temperature"])
            if self.method == "dfwf":
                loss = loss + cfg["feature_weight"] * distillation.feature_kd_loss(
                    z, old_z, y, self.freq
                )
        return loss

    def standard(self, cur, old):
        # Pad the logical batch once, then reduce current microbatches and replay separately.
        frame = cur if old is None else pd.concat([cur, old])
        x, t, y, _ = self.b.batches.pack(frame)
        for start in range(0, len(cur), self.cfg["micro"]):
            stop = min(start + self.cfg["micro"], len(cur))
            loss = self.task_loss(x[start:stop], t[start:stop], y[start:stop])
            (loss * ((stop - start) / len(cur))).backward()
        if self.method == "ewc":
            ewc.ewc_penalty(
                self.model, self.b.theta, self.b.fisher, self.cfg["ewc_lambda"]
            ).backward()
        if old is not None:
            n = len(cur)
            scores = self.model(x[n:], t[n:])
            loss = self.cfg["replay_ce_weight"] * F.cross_entropy(
                scores, y[n:], weight=self.weights
            )
            if self.method == "derpp":
                target = self.b.memory.target(old, self.device)
                loss = loss + self.cfg["logit_l2_weight"] * (scores - target).square().sum(1).mean()
            loss.backward()

    def smart_update(self, cur, old):
        x, t, y, _ = self.b.batches.pack(pd.concat([cur, old]))
        size = self.cfg["micro"]
        scores = torch.cat([self.model(a, b) for a, b in zip(x.split(size), t.split(size))])
        self.smart.observe(self.model, scores, y, len(cur))
        F.cross_entropy(scores, y).backward()

    def vrex_update(self, cur):
        # Differentiate the cross-domain objective at detached logits. Recompute each
        # microbatch with its own dropout state so only one graph is live at a time.
        memory = self.b.memory
        old = list(memory.partitions(self.b.replay_rng))
        targets = [memory.target(part, self.device) for part in old]
        chunks, logits, truth = [], [], []
        size = self.cfg["micro"]
        with torch.no_grad():
            for frame in [cur] + old:
                x, t, y, _ = self.b.batches.pack(frame)
                values = []
                for a, b in zip(x.split(size), t.split(size)):
                    chunks.append((a, b, rng(self.device)))
                    values.append(self.model(a, b))
                truth.append(y)
                logits.append(torch.cat(values).requires_grad_(True))
        end = rng(self.device)
        total = vrex_loss(logits, truth, targets, self.step, self.cfg)
        grads = torch.autograd.grad(total, logits)
        for (a, b, state), g in zip(
            chunks, [v for grad in grads for v in grad.split(size)], strict=True
        ):
            set_rng(state)
            self.model(a, b).backward(g)
        set_rng(end)

    def epoch(self, index):
        if self.method in ADAPTERS:
            self.model.eval()
            if self.method == "inflora":
                self.model._inflora_head_mode, self.model._inflora_current = "current", self.stage
            if self.method == "e2_lora":
                self.model._e2_mode = "concat"
        else:
            self.model.train_mode(self.job.scope)
        for cur, old in self.tasks(index):
            self.opt.zero_grad(set_to_none=True)
            if self.smart:
                self.smart_update(cur, old)
            elif self.method == "vrex":
                self.vrex_update(cur)
            else:
                self.standard(cur, old)
            self.opt.step()
            self.step += 1
        if self.method == "inflora":
            self.model._inflora_head_mode = "max"
        if self.method == "e2_lora":
            self.model._e2_mode = "max"
        self.schedule.step()

    def snapshot(self):
        state = dict(
            weights=slim(self.model),
            step=self.step,
            opt=self.opt.state_dict(),
            schedule=self.schedule.state_dict(),
            rng=rng(self.device),
            draws=self.b.replay_rng.bit_generator.state,
        )
        if self.smart:
            sch = self.smart.sched
            state["smart"] = dict(
                pending=self.smart.pending,
                rng=self.smart.rng.bit_generator.state,
                lam=float(sch.lam),
                nM=sch.nM,
                nD=sch.nD,
                cos=sch.cos,
            )
        return state

    def resume(self, state):
        restore(self.model, state["weights"])
        self.opt.load_state_dict(state["opt"])
        self.schedule.load_state_dict(state["schedule"])
        self.step = state["step"]
        self.b.replay_rng.bit_generator.state = state["draws"]
        if self.smart:
            s = state["smart"]
            self.smart.pending = s["pending"]
            self.smart.rng.bit_generator.state = s["rng"]
            for k in ("lam", "nM", "nD", "cos"):
                setattr(self.smart.sched, k, s[k])
        set_rng(state["rng"])

    def fit(self, valid, directory):
        cfg = self.cfg
        progress = directory / "epoch.pt"
        status = dict(epoch=0, best=-1.0, selected=0, stale=0, stop=False)
        best = None
        if progress.exists():
            state = load(progress)
            self.resume(state)
            status, best = state["status"], state["best"]
            del state
        for i in range(status["epoch"], cfg["epochs"]):
            if status["stop"]:
                break
            self.epoch(i)
            p = infer(self.model, self.b.batches, valid, size=cfg["eval_batch"])
            require(torch.isfinite(p).all(), "Nonfinite validation scores.")
            score = validation(valid, p, cfg["validation"])
            status["stale"] = 0 if score > status["best"] else status["stale"] + 1
            status["epoch"] = i + 1
            if score >= status["best"]:
                best = slim(self.model)
                status.update(best=score, selected=i + 1)
            status["stop"] = bool(
                cfg["patience"]
                and i + 1 >= cfg["min_epochs"]
                and status["stale"] >= cfg["patience"]
            )
            save(progress, self.snapshot() | dict(status=status, best=best))
        restore(self.model, best)
        return status | {"updates": self.step}
