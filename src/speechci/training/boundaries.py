"""State transitions run on the selected checkpoint and the departing TRAIN split."""

import numpy as np
import torch

from speechci.methods import e2_lora as e2
from speechci.methods import ewc, inflora, sd_lora
from speechci.methods.memory import Memory, retain
from speechci.methods.targets import decoder_valid_mask
from speechci.models.whisper import infer
from speechci.plan import REPLAY

ADAPTERS = {"inflora", "sd_lora", "e2_lora"}


def generator(seed):
    return torch.Generator().manual_seed(seed)


class Boundary:
    def __init__(self, job, cfg, batches):
        self.job = job
        self.method = job.method
        self.cfg = cfg
        self.batches = batches
        self.memory = Memory(batches.inv.rows("train").iloc[:0])
        self.fisher = self.theta = None
        self.bases = {}
        self.gaussians = {}
        self.align_rng = generator(job.seed * 7919 + 53)
        self.replay_rng = np.random.default_rng([job.seed, 0x7E5])

    def kv(self, model, frame):
        b = self.batches
        return inflora.collect_kv_statistics(model, b.stream(frame), b.device, b.eos, 1)["C"]

    def open(self, model, stage, train):
        """Install the new branch before constructing the stage optimizer."""
        seed = self.job.seed
        if self.method == "inflora":
            inflora.attach_heads(model, stage, seed * 7919 + 43)
            inflora.open_domain(
                model, stage - 1, self.kv(model, train), self.bases, self.cfg["rank"]
            )
            inflora.set_trainable(model, stage)
        elif self.method == "sd_lora":
            sd_lora.open_branch(model, stage - 1, generator(seed * 7919 + 53 + stage - 1))
            sd_lora.set_trainable(model, stage)
        elif self.method == "e2_lora":
            for group in model.e2_groups.values():
                group.add_task(e2.CONFIG | self.cfg)
            e2.add_head(model, model.e2_heads[0].in_features, 3, seed * 7919 + 59 + stage)
            model.requires_grad_(False)
            for group in model.e2_groups.values():
                group.e2_lora_A[-1].requires_grad_(True)
            model.e2_heads[-1].requires_grad_(True)
        else:
            model.scope(self.job.scope)

    def close(self, model, stage, train):
        method = self.method
        seed = self.job.seed
        model.eval()
        # The last stage still needs the E2 transform and alignment.
        if method == "e2_lora":
            if not stage:
                e2.attach(model, convert_parent=True)
                e2.attach_heads(model, 3)
            self.energy(model, stage, train)
        if stage == 2:
            return
        if method in REPLAY:
            add = retain(train, seed, stage, self.job.budget)
            if method == "vrex":
                add = add.sort_values(["participant_key", "segment_key"])
            targets = (
                infer(model, self.batches, add, output="logits")
                if method in ("derpp", "vrex")
                else None
            )
            self.memory.append(add, targets)
        elif method == "ewc":
            model.scope("all")
            selected = train.groupby("participant_key", sort=True).sample(n=1, random_state=seed)
            fresh, _ = ewc.estimate_fisher(
                model, self.batches.stream(selected, 1), self.batches.device
            )
            self.fisher = ewc.consolidate_fisher(self.fisher, fresh, self.cfg["fisher_gamma"])
            self.theta = ewc.snapshot_theta_star(model)
        elif method == "inflora":
            if not stage:
                inflora.attach_branches(model, 2, self.cfg["rank"])
                inflora.attach_heads(model, 0)
            inflora.gpm_update(
                self.bases, self.kv(model, train), stage, 3, self.cfg["subspace_lamb"], 1.0
            )
        elif method == "sd_lora":
            if not stage:
                sd_lora.attach(model, rank=self.cfg["rank"])
            else:
                sd_lora.finish_branch(model, stage - 1)

    def energy(self, model, stage, train):
        cfg = e2.CONFIG | self.cfg
        model.requires_grad_(False)
        order = np.random.default_rng([self.job.seed + stage, 0xE2]).permutation(len(train))
        proxy = train.iloc[sorted(order[: cfg["proxy_segments"]])]
        with torch.no_grad():
            for x, ids, _, _ in self.batches.stream(proxy):
                mask = decoder_valid_mask(ids, self.batches.eos)
                for g in model.e2_groups.values():
                    g.collect, g._mask = True, mask
                model(x, ids)
            for g in model.e2_groups.values():
                g.collect, g._mask = False, None
                g.energy_transform()
        features = infer(model, self.batches, train, output="h").numpy()
        for c in sorted(train.label.unique()):
            x = features[train.label.to_numpy() == c]
            mean, cov = e2.class_stats(x, cfg["cov_reg"])
            self.gaussians[(stage, int(c))] = (mean.tolist(), cov)
        if stage:
            e2.classifier_alignment(
                model, self.gaussians, stage, cfg, self.batches.device, self.align_rng
            )

    def state(self, model):
        aux = {}
        if self.method in REPLAY:
            aux["roster"] = [
                (k, int(s))
                for k, s in zip(self.memory.rows.segment_key, self.memory.rows.first_seen_stage)
            ]
            aux["targets"] = self.memory.logits
            aux["rng"] = self.replay_rng.bit_generator.state
        elif self.method == "ewc":
            aux.update(fisher=self.fisher, theta=self.theta)
        elif self.method == "inflora":
            aux["bases"] = self.bases
        elif self.method == "e2_lora":
            aux.update(
                shapes=e2.group_shapes(model),
                gaussians=self.gaussians,
                align_rng=self.align_rng.get_state(),
                eigenvalues={k: g.eigenvalues for k, g in model.e2_groups.items()},
            )
        return aux

    def rebuild(self, model, aux, stage):
        """Restore structure and memory before loading weights. No old forward passes."""
        if self.method in REPLAY:
            frame = self.batches.inv.rows("train").set_index("segment_key", drop=False)
            keys, stages = zip(*aux["roster"])
            self.memory = Memory(
                frame.loc[list(keys)].assign(first_seen_stage=list(stages)), aux["targets"]
            )
            self.replay_rng.bit_generator.state = aux["rng"]
        elif self.method == "ewc":
            self.fisher, self.theta = aux["fisher"], aux["theta"]
        elif self.method == "inflora":
            inflora.attach_branches(model, 2, self.cfg["rank"])
            inflora.attach_heads(model, stage)
            self.bases = {k: v.to(self.batches.device) for k, v in aux["bases"].items()}
        elif self.method == "sd_lora":
            sd_lora.attach(model, rank=self.cfg["rank"])
            model.sdl_n_active = stage
            model.sdl_n_old = min(stage, 1)
        elif self.method == "e2_lora":
            e2.skeleton(model, aux["shapes"], stage + 1, 3)
            self.gaussians = aux["gaussians"]
            self.align_rng.set_state(aux["align_rng"])
            for k, g in model.e2_groups.items():
                g.eigenvalues = aux["eigenvalues"][k]
