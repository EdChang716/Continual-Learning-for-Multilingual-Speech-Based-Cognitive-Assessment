"""SD-LoRA, speech domain adaptation of Wu et al. (ICLR 2025).

The parent and fusion stay fixed. New q/v directions and task magnitudes
train with the shared MLP. A saved norm factor preserves the predictor
when directions freeze at each transition. See docs/methods.md.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

SOURCE = {
    "repo": "https://github.com/WuYichen-97/SD-Lora-CL",
    "commit": "8bacded6eb44786db071f66fb90a87dd660d94ea",
    "files": ["backbone/lora.py", "models/sdlora.py"],
    "variant": "base (no RR, no KD)",
}
CONFIG = {"rank": 16, "magnitude_init": 0.8, "targets": ("q_proj", "v_proj"), "n_branches": 2}


def target_modules(model) -> list[tuple[str, nn.Module]]:
    """(name, module) for q_proj and v_proj of every attention block in the project's LoRA region (the blocks
    whose k/v are PEFT LoRA targets -- the same region the InfLoRA port uses)."""
    from .inflora import attention_blocks

    out = []
    for blk, _, _ in attention_blocks(model):
        for t in CONFIG["targets"]:
            out.append((f"{blk}.{t}", model.get_submodule(f"{blk}.{t}")))
    return out


def _dims(m):
    base = m.get_base_layer() if hasattr(m, "get_base_layer") else getattr(m, "base_layer", m)
    return base.in_features, base.out_features


def _ref(m):
    base = m.get_base_layer() if hasattr(m, "get_base_layer") else getattr(m, "base_layer", m)
    return base.weight


def attach(model, rank: int = CONFIG["rank"], n: int = CONFIG["n_branches"]) -> None:
    """Allocate `n` (A, B, rho) branch slots on every target and `n` shared magnitudes; no branch is active yet.

    model.sdl_n_active  -- branches that contribute (opened);
    model.sdl_n_old     -- leading branches in the normalised 'earlier task' form (n_old <= n_active).
    Parameter names contain ``lora_`` so save_slim keeps them (and is_base_whisper_param excludes them)."""
    if hasattr(model, "sdl_lora_magnitudes"):
        raise AssertionError("SD-LoRA already attached")
    ref = next(model.parameters())
    model.sdl_lora_magnitudes = nn.ParameterList(
        [
            nn.Parameter(
                torch.full((), CONFIG["magnitude_init"], device=ref.device, dtype=torch.float32),
                requires_grad=False,
            )
            for _ in range(n)
        ]
    )
    model.sdl_n_active, model.sdl_n_old = 0, 0
    mags, state = model.sdl_lora_magnitudes, model
    for _, m in target_modules(model):
        d_in, d_out = _dims(m)
        w = _ref(m)
        m.sdl_lora_A = nn.ParameterList(
            [
                nn.Parameter(
                    torch.zeros(rank, d_in, device=w.device, dtype=torch.float32),
                    requires_grad=False,
                )
                for _ in range(n)
            ]
        )
        m.sdl_lora_B = nn.ParameterList(
            [
                nn.Parameter(
                    torch.zeros(d_out, rank, device=w.device, dtype=torch.float32),
                    requires_grad=False,
                )
                for _ in range(n)
            ]
        )
        m.sdl_lora_rho = nn.ParameterList(
            [
                nn.Parameter(
                    torch.ones((), device=w.device, dtype=torch.float32), requires_grad=False
                )
                for _ in range(n)
            ]
        )
        m._sdl_owner = [state]  # list: not registered as a submodule; deepcopy maps it to the copy
        m._sdl_mags = [mags]

        def hook(mod, inputs, output):
            owner = mod._sdl_owner[0]
            if owner.sdl_n_active == 0:
                return output
            x = inputs[0].float()
            mg = mod._sdl_mags[0]
            delta = 0.0
            for i in range(owner.sdl_n_active):
                A, B = mod.sdl_lora_A[i], mod.sdl_lora_B[i]
                ba = F.linear(F.linear(x, A), B)
                if (
                    i < owner.sdl_n_old
                ):  # earlier task: source-normalised direction, frozen rho compensation
                    ba = ba * (mod.sdl_lora_rho[i] / (torch.linalg.norm(B) * torch.linalg.norm(A)))
                delta = delta + mg[i] * ba
            return output + delta.to(output.dtype)

        m.register_forward_hook(hook)


def open_branch(model, branch: int, generator: torch.Generator) -> dict:
    """Source reset_parameters for the new branch: A kaiming_uniform(a=sqrt(5)), B = 0, magnitude 0.8."""
    if branch != model.sdl_n_active or model.sdl_n_old != branch:
        raise AssertionError(
            f"open_branch({branch}) with n_active={model.sdl_n_active} n_old={model.sdl_n_old}"
        )
    with torch.no_grad():
        for _, m in target_modules(model):
            A = torch.empty(m.sdl_lora_A[branch].shape, dtype=torch.float32)
            nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=generator)
            m.sdl_lora_A[branch].copy_(A.to(m.sdl_lora_A[branch].device))
            m.sdl_lora_B[branch].zero_()
        model.sdl_lora_magnitudes[branch].fill_(CONFIG["magnitude_init"])
    model.sdl_n_active = branch + 1
    return {
        "branch": branch,
        "magnitude_init": CONFIG["magnitude_init"],
        "A_init": "kaiming_uniform(a=sqrt(5))",
        "B_init": "zeros",
        "n_modules": len(target_modules(model)),
    }


def finish_branch(model, branch: int) -> dict:
    """Stage transition: the finished current branch becomes an earlier task (normalised form), with rho recorded
    so that alpha * rho * BAx/(|B||A|) == alpha * BAx exactly (incoming predictor preserved)."""
    if branch != model.sdl_n_active - 1 or model.sdl_n_old != branch:
        raise AssertionError(
            f"finish_branch({branch}) with n_active={model.sdl_n_active} n_old={model.sdl_n_old}"
        )
    rho, rel = {}, {}
    alpha = model.sdl_lora_magnitudes[branch].detach().double()
    with torch.no_grad():
        for name, m in target_modules(model):
            A, B = m.sdl_lora_A[branch], m.sdl_lora_B[branch]
            r = torch.linalg.norm(B) * torch.linalg.norm(A)
            # no epsilon: a zero / non-finite norm product is rejected here (fail closed); afterwards A, B and rho are
            # frozen, so the denominator ||B||*||A|| stays this same positive constant
            if not torch.isfinite(r) or float(r) <= 0.0:
                raise AssertionError(
                    f"{name}: branch {branch} has zero/invalid norm product {float(r)}"
                )
            before = alpha * (B.double() @ A.double())  # current form: alpha * B A
            m.sdl_lora_rho[branch].copy_(r)
            after = (
                alpha
                * m.sdl_lora_rho[branch].double()
                * (B.double() @ A.double())
                / (torch.linalg.norm(B).double() * torch.linalg.norm(A).double())
            )  # earlier-task form
            rel[name] = float((after - before).norm() / before.norm().clamp_min(1e-300))
            rho[name] = float(r)
    model.sdl_n_old = branch + 1
    worst = max(rel.values())
    if worst > 1e-6:
        raise AssertionError(
            f"transition changed an effective per-module update (max rel diff {worst})"
        )
    return {
        "branch": branch,
        "rho": rho,
        "magnitude_carried": float(model.sdl_lora_magnitudes[branch].detach()),
        "effective_update_rel_diff": rel,
        "effective_update_rel_diff_max": worst,
    }


def set_trainable(model, stage: int) -> list[str]:
    """Stage t >= 1 (branch t-1 current): every opened magnitude, current A/B on all targets, classifier H."""
    for p in model.parameters():
        p.requires_grad_(False)
    cur = stage - 1
    if model.sdl_n_active != stage or model.sdl_n_old != cur:
        raise AssertionError("set_trainable called in the wrong lifecycle state")
    names = []
    for i in range(stage):
        model.sdl_lora_magnitudes[i].requires_grad_(True)
        names.append(f"sdl_lora_magnitudes.{i}")
    for name, m in target_modules(model):
        m.sdl_lora_A[cur].requires_grad_(True)
        m.sdl_lora_B[cur].requires_grad_(True)
        names += [f"{name}.sdl_lora_A.{cur}", f"{name}.sdl_lora_B.{cur}"]
    for n_, p in model.cross_fusion_head.named_parameters():
        p.requires_grad_(True)
        names.append(f"cross_fusion_head.{n_}")
    return names
