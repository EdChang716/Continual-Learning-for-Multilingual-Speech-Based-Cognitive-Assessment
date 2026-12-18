"""InfLoRA for a shared diagnosis vocabulary.

The speech port adapts Liang and Li's domain-incremental implementation.
SOURCE records the upstream repository, revision and modules. We estimate
input second moments at key and value projections. Each new branch starts
in the residual subspace, with fixed A and trainable B. Only its new MLP
and B train. The English parent's MLP remains the first head. Validation
and inference take the per-class maximum over seen heads.
"""

from __future__ import annotations

import copy
import hashlib
import math
import types

import torch
import torch.nn.functional as F
from torch import nn

SOURCE = {
    "repo": "https://github.com/liyuanliang/InfLoRA",
    "commit": "e08b00ed",
    "files": [
        "methods/inflora_domain.py",
        "models/sinet_inflora.py",
        "models/vit_inflora.py (Attention_LoRA)",
        "configs/domainnet_inflora.json",
    ],
}
CONFIG = {"rank": 30, "lamb": 0.95, "lame": 1.0, "total_sessions": 3, "num_classes": 3}


# ---------------------------------------------------------------- targets / branches
def attention_blocks(model) -> list[tuple[str, nn.Module, nn.Module]]:
    """(block name, k_proj, v_proj) for every attention block whose k/v are PEFT LoRA targets (project region)."""
    from .targets import lora_targets

    tg = dict(lora_targets(model))
    out = []
    for name in sorted(tg):
        if name.endswith(".k_proj"):
            blk = name[: -len(".k_proj")]
            if blk + ".v_proj" not in tg:
                raise ValueError(f"{blk}: k_proj adapted but v_proj not")
            out.append((blk, tg[name], tg[blk + ".v_proj"]))
    if not out:
        raise ValueError("no adapted attention blocks")
    return out


def _dims(m):
    base = m.get_base_layer() if hasattr(m, "get_base_layer") else m.base_layer
    return base.in_features, base.out_features


def attach_branches(model, n: int, rank: int) -> None:
    """Ensure `n` (A, B) branches on every adapted k_proj and v_proj (forward hook adds sum_t B_t A_t x)."""
    for _, k, v in attention_blocks(model):
        for m in (k, v):
            d_in, d_out = _dims(m)
            if not hasattr(m, "inflora_lora_A"):
                m.inflora_lora_A, m.inflora_lora_B = nn.ParameterList(), nn.ParameterList()

                def hook(mod, inputs, output):
                    if len(mod.inflora_lora_A) == 0:
                        return output
                    x = inputs[0]
                    w = torch.stack(
                        [B @ A for A, B in zip(mod.inflora_lora_A, mod.inflora_lora_B)]
                    ).sum(0)
                    return output + F.linear(x.to(w.dtype), w).to(output.dtype)

                m.register_forward_hook(hook)
            ref = next(m.parameters())
            while len(m.inflora_lora_A) < n:
                m.inflora_lora_A.append(
                    nn.Parameter(
                        torch.zeros(rank, d_in, device=ref.device, dtype=ref.dtype),
                        requires_grad=False,
                    )
                )
                m.inflora_lora_B.append(
                    nn.Parameter(
                        torch.zeros(d_out, rank, device=ref.device, dtype=ref.dtype),
                        requires_grad=False,
                    )
                )


# ---------------------------------------------------------------- head pool
def attach_heads(model, n_new: int, seed: int | None = None) -> None:
    """classifier_pool: [model.cross_fusion_head (domain 0 = parent head)] + model.inflora_heads[...]."""
    if not hasattr(model, "inflora_heads"):
        model.inflora_heads = nn.ModuleList()
        model._inflora_head_mode = "max"
        model._inflora_current = 0

        def classify_z(self, z):
            if self._inflora_head_mode == "current":
                t = self._inflora_current
                return (self.cross_fusion_head if t == 0 else self.inflora_heads[t - 1])(z)
            outs = [self.cross_fusion_head(z)] + [h(z) for h in self.inflora_heads]
            return (
                torch.stack(outs, 0).max(0).values
            )  # argmax(concat) mod C == argmax(per-class max)

        model.classify_z = types.MethodType(classify_z, model)
    ref = next(model.cross_fusion_head.parameters())
    while len(model.inflora_heads) < n_new:
        with torch.random.fork_rng(devices=[]):
            if seed is not None:
                torch.manual_seed(int(seed) + len(model.inflora_heads))
            h = copy.deepcopy(model.cross_fusion_head)
            for mod in h.modules():
                if hasattr(mod, "reset_parameters"):
                    mod.reset_parameters()
        model.inflora_heads.append(h.to(ref.device))


def set_trainable(model, t: int) -> list[str]:
    """Domain t >= 1: branch t-1 (B_k, B_v) and head t-1 (classifier_pool[t]); everything else frozen."""
    for p in model.parameters():
        p.requires_grad_(False)
    names = []
    for blk, k, v in attention_blocks(model):
        for tag, m in (("k", k), ("v", v)):
            m.inflora_lora_B[t - 1].requires_grad_(True)
            names.append(f"{blk}.{tag}_proj.inflora_lora_B.{t - 1}")
    for n_, p in model.inflora_heads[t - 1].named_parameters():
        p.requires_grad_(True)
        names.append(f"inflora_heads.{t - 1}.{n_}")
    return names


# ---------------------------------------------------------------- statistics / A init / GPM
class KVInputStats:
    """cur_matrix per attention block: token-mean of x x^T at the k/v input (source Attention_LoRA get_cur_feat)."""

    def __init__(self, model):
        self.blocks = attention_blocks(model)
        self.sums, self.counts, self.handles, self.decoder_mask = {}, {}, [], None
        for blk, k, _ in self.blocks:

            def hook(mod, inputs, _name=blk):
                x = inputs[0].detach()
                mask = self.decoder_mask
                flat = (
                    x[mask.to(x.device)]
                    if mask is not None and x.shape[1] == mask.shape[1]
                    else x.reshape(-1, x.shape[-1])
                )
                flat = flat.double()
                if _name not in self.sums:
                    self.sums[_name] = torch.zeros(
                        flat.shape[1], flat.shape[1], dtype=torch.float64, device=flat.device
                    )
                    self.counts[_name] = 0
                self.sums[_name].add_(flat.T @ flat)
                self.counts[_name] += int(flat.shape[0])

            self.handles.append(k.register_forward_pre_hook(hook))

    def close(self) -> dict:
        for h in self.handles:
            h.remove()
        return {n: self.sums[n] / max(self.counts[n], 1) for n in self.sums}


@torch.no_grad()
def collect_kv_statistics(model, loader, device, eos_id: int, prompt_len: int) -> dict:
    from .targets import decoder_valid_mask

    model.eval()
    st = KVInputStats(model)
    n = 0
    try:
        for iv, dii, _, _ in loader:
            st.decoder_mask = decoder_valid_mask(dii, eos_id, prompt_len)
            model(iv.to(device), dii.to(device))
            n += int(iv.shape[0])
    finally:
        mats = st.close()
    return {"C": mats, "n_segments": n, "tokens": dict(st.counts)}


def init_branch_A(C: torch.Tensor, feature_mat: torch.Tensor | None, rank: int) -> torch.Tensor:
    """Source _train: cur = C - feature_mat @ C (t > 0); U, S, V = svd(cur); A = U[:, :rank].T / sqrt(3)."""
    C = C.double()
    if feature_mat is not None:
        C = C - feature_mat.double() @ C
    U, _, _ = torch.linalg.svd(C, full_matrices=False)
    return (U[:, :rank].T / math.sqrt(3)).clone()


def gpm_update(
    features: dict, mats: dict, cur_task: int, total_sessions: int, lamb: float, lame: float
) -> dict:
    """Port of InfLoRA_domain.update_GPM (numpy float64 SVD -> torch float64 SVD)."""
    threshold = (lame - lamb) * cur_task / total_sessions + lamb
    log = {"threshold": threshold, "blocks": {}}
    for name, act in mats.items():
        act = act.double()
        if name not in features:
            U, S, _ = torch.linalg.svd(act, full_matrices=False)
            ratio = (S**2) / (S**2).sum()
            acc, r = 0.0, 0
            for v in ratio.tolist():  # == np.sum(np.cumsum(ratio) < threshold) (monotone cumsum)
                acc += v
                if acc < threshold:
                    r += 1
                else:
                    break
            features[name] = U[:, : max(r, 1)].clone()
            log["blocks"][name] = {"r_added": r}
            continue
        _, S1, _ = torch.linalg.svd(act, full_matrices=False)
        total = float((S1**2).sum())
        basis = features[name]
        act_hat = act - basis @ (basis.T @ act)
        U, S, _ = torch.linalg.svd(act_hat, full_matrices=False)
        ratio = ((S**2) / total).tolist()
        acc = (total - float((S**2).sum())) / total
        r = 0
        for v in ratio:
            if acc < threshold:
                acc += v
                r += 1
            else:
                break
        if r:
            Ui = torch.cat([basis, U[:, :r]], 1)
            features[name] = Ui[:, : Ui.shape[0]] if Ui.shape[1] > Ui.shape[0] else Ui
        log["blocks"][name] = {"r_added": r, "skipped": r == 0}
    for name in features:
        log["blocks"].setdefault(name, {})["basis_rank"] = int(features[name].shape[1])
    return log


def feature_mats(features: dict) -> dict:
    return {n: (b @ b.T) for n, b in features.items()}


def open_domain(model, branch: int, C: dict, features: dict, rank: int) -> dict:
    """Write A (same for k and v) of `branch` from the current statistics projected off the GPM bases; B = 0."""
    fm = feature_mats(features)
    t = branch
    rep = {}
    for blk, k, v in attention_blocks(model):
        A = init_branch_A(C[blk], fm.get(blk), rank)
        for m in (k, v):
            with torch.no_grad():
                m.inflora_lora_A[t].copy_(A.to(m.inflora_lora_A[t].dtype))
                m.inflora_lora_B[t].zero_()
        rep[blk] = {"A_sha256": hashlib.sha256(A.float().cpu().numpy().tobytes()).hexdigest()[:16]}
    return rep
