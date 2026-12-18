"""Slim, local-only checkpoints and deterministic execution."""

import os

import torch

from speechci.data.manifest import require


def deterministic(device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    if device == "cuda":
        require(
            os.environ["CUBLAS_WORKSPACE_CONFIG"] in (":4096:8", ":16:8")
            and torch.cuda.is_available(),
            "CUDA or deterministic workspace unavailable.",
        )


def rng(device):
    return (torch.get_rng_state(), torch.cuda.get_rng_state() if device == "cuda" else None)


def set_rng(state):
    cpu, cuda = state
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda)


def base(name):
    return name.startswith("speech_transformer.") and "lora_" not in name


def slim(model):
    return {
        k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items() if not base(k)
    }


def restore(model, weights):
    require(not any(base(k) for k in weights), "Base weight replacement refused.")
    missing, extra = model.load_state_dict(weights, strict=False)
    require(not extra and all(base(k) for k in missing), "Checkpoint incompatible with model.")
    return model


def save(file, obj):
    tmp = file.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(file)


def load(file):
    return torch.load(file, map_location="cpu", weights_only=True)
