"""Online EWC. Estimate the predictive Fisher at each selected boundary."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def protected_named_parameters(model):
    """Every currently-trainable parameter — the set EWC penalizes drift on."""
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def ewc_penalty(model, theta_star: dict | None, fisher: dict | None, lam: float) -> torch.Tensor:
    """(lambda/2) * sum_i F_i * (theta_i - theta_star_i)^2.

    The shared source supplies the initial parameter and Fisher snapshots."""
    device = next(model.parameters()).device
    if theta_star is None or fisher is None:
        return torch.zeros((), device=device)
    total = torch.zeros((), device=device)
    for name, p in protected_named_parameters(model):
        if name not in theta_star:
            continue
        total = total + (fisher[name].to(device) * (p - theta_star[name].to(device)) ** 2).sum()
    return 0.5 * lam * total


@torch.no_grad()
def snapshot_theta_star(model) -> dict:
    return {n: p.detach().clone().cpu() for n, p in protected_named_parameters(model)}


def estimate_fisher(model, examples_loader, device, max_examples: int | None = None):
    """Exact three-label predictive model Fisher, averaged over inputs.

    For every input and every semantic class, square the gradient of
    ``log p(c|x)`` before weighting it by detached ``p(c|x)``.  This is not
    the observed-label empirical Fisher and not a squared batch gradient.

    `examples_loader` MUST yield batch size 1 (per-example gradients
    require it — the caller builds this with eval_bs=1, see main.py).
    Runs model.eval(), computes no optimizer step, does not alter
    parameters. Returns (fisher_dict, n_examples_used).
    """
    model.eval()
    protected = dict(protected_named_parameters(model))
    fisher = {
        n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in protected.items()
    }

    n_examples = 0
    for batch in examples_loader:
        input_values, decoder_input_ids, labels, _ = batch
        input_values = input_values.to(device)
        decoder_input_ids = decoder_input_ids.to(device)
        labels = labels.to(device)

        model.zero_grad(set_to_none=True)
        logits = model(input_values, decoder_input_ids).float()
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp().detach()
        if logits.size(0) != 1:
            raise ValueError("Predictive Fisher loader must use batch size 1")
        for class_index in range(logits.size(1)):
            grads = torch.autograd.grad(
                log_probs[0, class_index],
                list(protected.values()),
                retain_graph=class_index + 1 < logits.size(1),
                create_graph=False,
                allow_unused=True,
            )
            class_weight = float(probs[0, class_index])
            for (name, _), grad in zip(protected.items(), grads):
                if grad is not None:
                    fisher[name] += class_weight * grad.detach().float().cpu().pow(2)
        n_examples += input_values.size(0)
        if max_examples is not None and n_examples >= max_examples:
            break

    for name in fisher:
        fisher[name] /= max(1, n_examples)
    model.zero_grad(set_to_none=True)
    return fisher, n_examples


def consolidate_fisher(fisher_old: dict | None, fisher_new: dict, gamma: float) -> dict:
    """F_online = gamma * F_old + F_current."""
    if fisher_old is None:
        return fisher_new
    return {n: gamma * fisher_old.get(n, torch.zeros_like(v)) + v for n, v in fisher_new.items()}
