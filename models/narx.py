"""
NARX hydrological encoder.

Nonlinear autoregression with exogenous inputs: the gauge history is the
endogenous term, the rainfall history is the exogenous term. The previous
version emitted a single scalar that was then projected back up to 32
dimensions, so the "branch" carried no width to slice; this version emits the
sliced feature vector directly.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Scaler(nn.Module):
    def __init__(self, rate: float):
        super().__init__()
        self.rate = float(rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / self.rate if self.training and self.rate > 0 else x


class WaterNARX(nn.Module):
    """(gauge [B,T,1], rain [B,T,1]) -> feature vector [B, out_dim]."""

    def __init__(self, seq_len: int, out_dim: int, rate: float, hidden: int = 64):
        super().__init__()
        hid = max(int(hidden * rate), 4)
        self.proj = nn.Linear(2 * seq_len, hid)
        self.h1 = nn.Linear(hid, hid)
        self.bn1 = nn.BatchNorm1d(hid)
        self.h2 = nn.Linear(hid, hid)
        self.bn2 = nn.BatchNorm1d(hid)
        self.head = nn.Linear(hid, max(int(out_dim), 2))
        self.scaler = Scaler(rate)

    def forward(self, gauge: torch.Tensor, rain: torch.Tensor) -> torch.Tensor:
        b = gauge.size(0)
        x = torch.cat([gauge.reshape(b, -1), rain.reshape(b, -1)], dim=1)
        x = self.scaler(torch.nn.functional.gelu(self.proj(x)))
        x = self.scaler(torch.nn.functional.gelu(self.bn1(self.h1(x))))
        x = self.scaler(torch.nn.functional.gelu(self.bn2(self.h2(x))))
        return self.head(x)
