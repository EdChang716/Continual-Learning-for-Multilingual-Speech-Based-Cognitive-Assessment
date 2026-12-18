"""Prediction matching and the multiclass DFWF adaptation.

The feature term acts on normalized pre-classifier speech representations.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def lwf_loss(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 2.0
) -> torch.Tensor:
    """Teacher-to-student KL, summed over classes and averaged over rows.

    The temperature-square factor keeps the softened-gradient scale stable.
    All three fixed diagnosis logits participate, including AD at Chou.
    """
    student_logp = F.log_softmax(student_logits.float() / temperature, dim=-1)
    teacher_p = F.softmax(teacher_logits.float() / temperature, dim=-1)
    per_example = F.kl_div(student_logp, teacher_p, reduction="none").sum(dim=-1)
    return (temperature**2) * per_example.mean()


def feature_kd_loss(
    student_z: torch.Tensor,
    teacher_z: torch.Tensor,
    labels: torch.Tensor,
    class_sampling_prob: dict[int, float] | None = None,
) -> torch.Tensor:
    """Unbiased equal-class estimate of normalized squared feature distance.

    With segment-uniform sampling, ``class_sampling_prob[c]`` is the fraction
    of eligible training segments carrying class ``c``.  Multiplying row ``i``
    by ``1/(|S| p(y_i))`` makes the minibatch mean estimate an equal-class
    objective without dropping batches that happen not to contain a class.
    """
    student = F.normalize(student_z.float(), p=2, dim=-1, eps=1e-12)
    teacher = F.normalize(teacher_z.float(), p=2, dim=-1, eps=1e-12)
    distance = (student - teacher).pow(2).sum(dim=-1)
    if not class_sampling_prob:
        return distance.mean()
    classes = sorted(class_sampling_prob)
    n_classes = len(classes)
    weights = torch.empty_like(distance)
    for label in classes:
        probability = float(class_sampling_prob[label])
        if probability <= 0:
            raise ValueError(f"Non-positive sampling probability for class {label}: {probability}")
        weights[labels == label] = 1.0 / (n_classes * probability)
    return (weights * distance).mean()
