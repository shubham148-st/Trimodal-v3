"""
Classification losses.

The focal-loss definition here is the standard binary form:
    alpha_t = alpha for positives, (1 - alpha) for negatives
    loss    = -alpha_t (1 - p_t)^gamma log(p_t)

The submitted manuscript described negatives as receiving no alpha_t term and
called the modulation factor "dynamic over time"; both statements were wrong.
The implementation was already mostly correct, but it also multiplied in a
`pos_weight` while alpha was applied, i.e. it corrected for class imbalance
twice. That is now opt-in and off by default.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0,
                 pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=self.pos_weight)
        p = torch.sigmoid(logits)
        p_t = targets * p + (1.0 - targets) * (1.0 - p)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        return (alpha_t * (1.0 - p_t).pow(self.gamma) * bce).mean()


class WeightedBCE(nn.Module):
    """Class-weighted BCE, the standard imbalance baseline for the ablation."""

    def __init__(self, alpha: float = 0.75):
        super().__init__()
        self.register_buffer("weight", torch.tensor([1.0 - alpha, alpha]))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(logits.device)
        return F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none",
            pos_weight=(w[1] / w[0])).mean()


def build_loss(name: str, alpha: float = 0.75, gamma: float = 2.0) -> nn.Module:
    if name == "focal":
        return FocalLoss(alpha=alpha, gamma=gamma)
    if name == "wce":
        return WeightedBCE(alpha=alpha)
    if name == "ce":
        return nn.BCEWithLogitsLoss()
    raise ValueError(f"unknown loss {name!r}")
