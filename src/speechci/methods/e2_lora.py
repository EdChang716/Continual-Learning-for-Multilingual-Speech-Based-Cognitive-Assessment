"""Energy-structured adaptation of Whisper attention and feed-forward layers.

This speech port follows Li et al. and the domain-incremental code listed
in SOURCE. The parent supplies the first low-rank deltas and classifier.
Groups cover self-attention QKV, cross-attention Q and KV separately,
and the first feed-forward projection. Remaining base adapters stay frozen.

Each transition decomposes the current drift covariance on a training
proxy and releases low-energy directions for the next branch. Adaptation
updates the new A matrices and final linear classifier with distillation.
Alignment uses class-conditional Gaussian samples after model selection.
The decision uses the maximum across heads, following upstream code.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SOURCE = {
    "repo": "https://github.com/kiddo127/E2-LoRA",
    "commit": "b4fad496d832d7a1f54a6f5dc198e71ccfbe453c",
    "paper": "arXiv 2605.27482v1 (ICML 2026)",
    "files": [
        "domain_incremental_learning/models/vit_inc.py",
        "domain_incremental_learning/models/linears.py",
        "domain_incremental_learning/methods/e2lora.py",
        "domain_incremental_learning/methods/base.py",
        "domain_incremental_learning/trainer.py",
        "configs/Template_domainnet_e2lora.json",
    ],
}
CONFIG = {
    "init_threshold": 0.9999,
    "threshold_step": 1e-4,
    "T": 2.0,
    "kd_weight": 0.25,
    "proxy_segments": 64,
    "ca_epochs": 5,
    "ca_lr": 0.01,
    "ca_momentum": 0.9,
    "ca_weight_decay": 5e-4,
    "ca_samples_per_class": 256,
    "cov_reg": 2e-4,
    "num_classes": 3,
}


# ---------------------------------------------------------------- source numerics
def energy_threshold(eigenvalues: torch.Tensor, threshold: float) -> int:
    """get_energy_threshold: max(1, #{cumsum <= threshold * total} + 1)."""
    total = eigenvalues.sum()
    if not torch.isfinite(total) or total <= 0:
        raise ValueError("Cannot allocate ranks with zero or nonfinite energy.")
    mask = torch.cumsum(eigenvalues, 0) <= threshold * total
    return max(1, int(mask.sum().item()) + 1)


def allocate(eigs: list, d_out: int, t: int, cfg: dict = CONFIG):
    """add_task rank allocation for task t (1-indexed) given the eigenvalues of tasks 1..t-1."""
    thr = cfg["init_threshold"]
    keep = [energy_threshold(e, thr) for e in eigs]
    if d_out < t:
        raise ValueError("Insufficient output dimensions.")
    while sum(keep) > (t - 1) * d_out // t:
        thr -= cfg["threshold_step"]
        keep = [energy_threshold(e, thr) for e in eigs]
    return keep, thr


def principal_directions_from_cov(S: torch.Tensor, s: torch.Tensor, n: int):
    """Centred PCA from accumulated sum of outer products S and sum s over n rows (== source SVD on the batch)."""
    mu = s / n
    C = (S - n * torch.outer(mu, mu)) / (n - 1)
    evals, evecs = torch.linalg.eigh(C)
    order = torch.argsort(evals, descending=True)
    return evals[order].clamp_min(0), evecs[:, order]


def principal_directions_svd(act: torch.Tensor):
    """Literal port of get_principal_direction_svd (used by the tests as the reference)."""
    act = act.reshape(-1, act.shape[-1])
    n, d = act.shape
    act = act - act.mean(0, keepdim=True)
    _, S, Vh = torch.linalg.svd(act, full_matrices=False)
    vecs, vals = Vh.T, S**2 / (n - 1)
    if vecs.shape[1] < d:
        full = torch.eye(d, dtype=act.dtype)
        full[:, : vecs.shape[1]] = vecs
        vecs = full
        fv = torch.zeros(d, dtype=vals.dtype)
        fv[: len(vals)] = vals
        vals = fv
    order = torch.argsort(vals, descending=True)
    return vals[order], vecs[:, order]


# ---------------------------------------------------------------- branch group
class E2Group(nn.Module):
    """One adapted output space: A_k (r_k x d_in, trainable for the current task), B_k (d_out x r_k, frozen)."""

    def __init__(self, d_in: int, d_out: int, slices: list[tuple[int, int]]):
        super().__init__()
        self.d_in, self.d_out, self.slices = d_in, d_out, slices
        self.e2_lora_A = nn.ParameterList()
        self.e2_lora_B = nn.ParameterList()
        self.eigenvalues: list[torch.Tensor] = []
        self.teacher = False
        self.cov_S = self.cov_s = None
        self.cov_n = 0
        self.collect = False

    @property
    def n_tasks(self) -> int:
        return len(self.e2_lora_A)

    def add_task(self, cfg: dict = CONFIG) -> dict:
        t = self.n_tasks + 1
        ref = self.e2_lora_A[0] if t > 1 else None
        dev = ref.device if ref is not None else torch.device("cpu")
        rec = {"task": t}
        if t == 1:
            A = torch.zeros(self.d_out, self.d_in, device=dev)
            B = torch.eye(self.d_out, device=dev)
        else:
            keep, thr = allocate(self.eigenvalues, self.d_out, t, cfg)
            released = []
            for k in range(t - 1):
                Ak, Bk = self.e2_lora_A[k].data, self.e2_lora_B[k].data
                released.append(Bk[:, keep[k] :].clone())
                self.e2_lora_A[k] = nn.Parameter(Ak[: keep[k]].clone(), requires_grad=False)
                self.e2_lora_B[k] = nn.Parameter(Bk[:, : keep[k]].clone(), requires_grad=False)
            B = torch.cat(released, 1)
            A = torch.zeros(B.shape[1], self.d_in, device=dev)
            rec.update(keep=keep, threshold=thr, new_rank=int(B.shape[1]))
        self.e2_lora_A.append(nn.Parameter(A, requires_grad=False))
        self.e2_lora_B.append(nn.Parameter(B, requires_grad=False))
        return rec

    def weight(self, rows: tuple[int, int] | None = None) -> torch.Tensor:
        upto = self.n_tasks - (1 if self.teacher else 0)
        if upto <= 0:
            return None
        s, e = rows if rows is not None else (0, self.d_out)
        return torch.stack([self.e2_lora_B[k][s:e] @ self.e2_lora_A[k] for k in range(upto)]).sum(0)

    # proxy statistics of the CURRENT task's drift (B_t A_t x) over valid tokens
    def accumulate(self, x: torch.Tensor):
        W = (self.e2_lora_B[-1] @ self.e2_lora_A[-1]).double()
        y = F.linear(x.double(), W)
        if self.cov_S is None:
            self.cov_S = torch.zeros(self.d_out, self.d_out, dtype=torch.float64, device=y.device)
            self.cov_s = torch.zeros(self.d_out, dtype=torch.float64, device=y.device)
        self.cov_S.add_(y.T @ y)
        self.cov_s.add_(y.sum(0))
        self.cov_n += int(y.shape[0])

    def energy_transform(self) -> dict:
        """A_t <- U_r^T B_t A_t ; B_t <- U_r ; store eigenvalues."""
        evals, evecs = principal_directions_from_cov(self.cov_S, self.cov_s, self.cov_n)
        r = self.e2_lora_B[-1].shape[1]
        U = evecs[:, :r].to(self.e2_lora_B[-1].dtype)
        BA = self.e2_lora_B[-1].data @ self.e2_lora_A[-1].data
        newA = U.T @ BA
        err = float((U @ newA - BA).norm() / max(float(BA.norm()), 1e-30))
        self.e2_lora_A[-1].data = newA
        self.e2_lora_B[-1].data = U.contiguous()
        self.eigenvalues.append(evals.detach().float().cpu())
        rec = {
            "rank": r,
            "tokens": self.cov_n,
            "tokens_lt_dout": self.cov_n < self.d_out,
            "delta_rel_change": err,
            "energy_in_rank": float(evals[:r].sum() / max(float(evals.sum()), 1e-30)),
            "orthonormality_err": float(
                (U.T @ U - torch.eye(r, device=U.device, dtype=U.dtype)).abs().max()
            ),
        }
        self.cov_S = self.cov_s = None
        self.cov_n = 0
        return rec


def _base_dims(m):
    base = m.get_base_layer() if hasattr(m, "get_base_layer") else m.base_layer
    return base.in_features, base.out_features


def peft_delta(m) -> torch.Tensor:
    """Effective PEFT LoRA delta (eval): scaling * B @ A."""
    name = list(m.lora_A.keys())[0]
    return m.scaling[name] * (m.lora_B[name].weight @ m.lora_A[name].weight)


def build_groups(model) -> list[dict]:
    """Group the project-region PEFT targets: self-attn q|k|v, cross-attn q and k|v, fc1."""
    from .targets import lora_targets

    tg = dict(lora_targets(model))
    groups = []
    for name in sorted(tg):
        if name.endswith("self_attn.q_proj"):
            blk = name[: -len(".q_proj")]
            groups.append(
                {
                    "name": blk + ".qkv",
                    "modules": [blk + ".q_proj", blk + ".k_proj", blk + ".v_proj"],
                }
            )
        elif name.endswith("encoder_attn.q_proj"):
            blk = name[: -len(".q_proj")]
            groups.append({"name": blk + ".q", "modules": [blk + ".q_proj"]})
            groups.append({"name": blk + ".kv", "modules": [blk + ".k_proj", blk + ".v_proj"]})
        elif name.endswith(".fc1"):
            groups.append({"name": name, "modules": [name]})
    for g in groups:
        missing = [m for m in g["modules"] if m not in tg]
        if missing:
            raise ValueError(f"group {g['name']}: modules not adapted {missing}")
        g["objs"] = [tg[m] for m in g["modules"]]
    return groups


def _e2_hook(mod, inputs, output):
    g, sl = mod._e2_group, mod._e2_slice
    x = inputs[0]
    if g.collect and sl[0] == 0:
        mask = getattr(g, "_mask", None)
        xv = (
            x[mask.to(x.device)]
            if mask is not None and x.dim() == 3 and x.shape[1] == mask.shape[1]
            else x.reshape(-1, x.shape[-1])
        )
        g.accumulate(xv)
    W = g.weight(sl)
    return output if W is None else output + F.linear(x.to(W.dtype), W).to(output.dtype)


def skeleton(model, shapes: dict, n_heads: int, num_classes: int):
    """Rebuild the branch/heads structure of a saved run (shapes: group key -> [[r_k, d_in, d_out] ...])."""
    attach(model, convert_parent=False)
    for key, grp in model.e2_groups.items():
        for r, d_in, d_out in shapes[key]:
            ref = next(model.cross_fusion_head.parameters())
            grp.e2_lora_A.append(
                nn.Parameter(torch.zeros(r, d_in, device=ref.device), requires_grad=False)
            )
            grp.e2_lora_B.append(
                nn.Parameter(torch.zeros(d_out, r, device=ref.device), requires_grad=False)
            )
    attach_heads(model, num_classes)
    in_dim = model.e2_heads[0].in_features
    for i in range(1, n_heads):
        add_head(model, in_dim, num_classes, seed=i)


def group_shapes(model) -> dict:
    return {
        k: [
            [int(A.shape[0]), int(A.shape[1]), int(B.shape[0])]
            for A, B in zip(g.e2_lora_A, g.e2_lora_B)
        ]
        for k, g in model.e2_groups.items()
    }


def attach(model, convert_parent: bool) -> dict:
    """Attach one E2Group per group (hooks add the group's slice). With convert_parent, task 1 is created from the
    parent's PEFT deltas (B = I, A = stacked deltas) and those PEFT B are zeroed (function preserving)."""
    groups = build_groups(model)
    model.e2_groups = nn.ModuleDict()
    rep = {}
    for g in groups:
        dims = [_base_dims(m) for m in g["objs"]]
        d_in = dims[0][0]
        if any(d[0] != d_in for d in dims):
            raise ValueError(f"group {g['name']} modules have different inputs")
        slices, s = [], 0
        for _, d_out in dims:
            slices.append((s, s + d_out))
            s += d_out
        grp = E2Group(d_in, s, slices)
        key = g["name"].replace(".", "__")
        model.e2_groups[key] = grp
        for m, sl in zip(g["objs"], slices):
            object.__setattr__(
                m, "_e2_group", grp
            )  # not registered: deepcopy remaps it via the memo
            object.__setattr__(m, "_e2_slice", sl)
            m.register_forward_hook(_e2_hook)
        if convert_parent:
            ref = next(g["objs"][0].parameters())
            grp.add_task()
            with torch.no_grad():
                delta = torch.cat([peft_delta(m) for m in g["objs"]], 0)
                grp.e2_lora_A[0].data = delta.detach().clone().to(ref.device)
                grp.e2_lora_B[0].data = grp.e2_lora_B[0].data.to(ref.device)
                for m in g["objs"]:
                    name = list(m.lora_B.keys())[0]
                    m.lora_B[name].weight.zero_()
            rep[g["name"]] = {
                "d_in": d_in,
                "d_out": s,
                "parent_delta_fro": float(delta.detach().norm()),
            }
    return rep


def groups_of(model) -> dict:
    return dict(model.e2_groups.items())


def set_teacher(model, flag: bool):
    for g in model.e2_groups.values():
        g.teacher = flag


# ---------------------------------------------------------------- heads
def attach_heads(model, num_classes: int):
    """Domain-head pool on h; head 0 = the parent's final Linear(128, C)."""
    import types

    if hasattr(model, "e2_heads"):
        return
    model.e2_heads = nn.ModuleList([model.cross_fusion_head[-1]])
    model._e2_mode = "max"

    def classify_z(self, z):
        h = self.project_z(z)
        logits = torch.cat([hd(h) for hd in self.e2_heads], 1)
        if self._e2_mode == "concat":
            return logits
        C = num_classes
        per = logits.view(logits.shape[0], -1, C)
        return per.sum(1) if self._e2_mode == "sum" else per.max(1).values

    model.classify_z = types.MethodType(classify_z, model)


def add_head(model, in_dim: int, num_classes: int, seed: int):
    from torch.nn.init import trunc_normal_

    ref = next(model.e2_heads[0].parameters())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        h = nn.Linear(in_dim, num_classes)
        trunc_normal_(h.weight, std=0.02)
        nn.init.constant_(h.bias, 0)
    model.e2_heads.append(h.to(ref.device))


def kd_loss(stu_old: torch.Tensor, tea_old: torch.Tensor, T: float) -> torch.Tensor:
    return (
        F.kl_div(F.log_softmax(stu_old / T, 1), F.softmax(tea_old / T, 1), reduction="batchmean")
        * T
        * T
    )


# ---------------------------------------------------------------- classifier alignment (stage-2 compact classifier)
def class_stats(feats: np.ndarray, reg: float):
    mean = feats.mean(0)
    if len(feats) > 1:
        cov = torch.cov(torch.tensor(feats, dtype=torch.float64).T)
    else:
        cov = torch.zeros(feats.shape[1], feats.shape[1], dtype=torch.float64)
    return mean, cov + torch.eye(feats.shape[1], dtype=torch.float64) * reg


def classifier_alignment(
    model, stats: dict, cur_task: int, cfg: dict, device, gen: torch.Generator
) -> dict:
    """_stage2_compact_classifier over the (domain, class) pairs that have TRAIN support.

    stats: {(domain t_id, class c): (mean, cov)}; logits target = t_id * C + c over the concatenated heads."""
    C = cfg["num_classes"]
    for p in model.e2_heads.parameters():
        p.requires_grad_(True)
    params = list(model.e2_heads.parameters())
    opt = torch.optim.SGD(
        params, lr=cfg["ca_lr"], momentum=cfg["ca_momentum"], weight_decay=cfg["ca_weight_decay"]
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["ca_epochs"])
    keys = sorted(stats)
    n = cfg["ca_samples_per_class"]
    log = []
    for ep in range(cfg["ca_epochs"]):
        xs, ys = [], []
        for t_id, c in keys:
            mean, cov = stats[(t_id, c)]
            decay = (t_id + 1) / (cur_task + 1) * 0.1
            mu = torch.tensor(mean, dtype=torch.float64) * (0.9 + decay)
            L = torch.linalg.cholesky(cov.float())
            z = torch.randn(n, mu.shape[0], generator=gen)
            xs.append(mu.float() + z @ L.T)
            ys.extend([t_id * C + c] * n)
        x = torch.cat(xs).to(device)
        y = torch.tensor(ys, device=device)
        perm = torch.randperm(len(x), generator=gen).to(device)
        x, y = x[perm], y[perm]
        tot = 0.0
        for i in range(len(keys)):
            inp, tgt = x[i * n : (i + 1) * n], y[i * n : (i + 1) * n]
            logits = torch.cat([hd(inp) for hd in model.e2_heads], 1)
            loss = F.cross_entropy(logits, tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
        sch.step()
        log.append({"epoch": ep + 1, "loss": tot / max(1, len(keys))})
    for p in model.e2_heads.parameters():
        p.requires_grad_(False)
    return {"pairs": [list(k) for k in keys], "log": log}
