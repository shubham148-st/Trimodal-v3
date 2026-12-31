"""
Time-Series Mixer (TSMixer) rainfall encoder.

All-MLP, alternating temporal and channel mixing (Ekambaram et al., KDD 2023).
Batch normalisation keeps running statistics so that each federated client can
retain its own statistics (static BN); whether those statistics are aggregated
is decided by the server, not by this module.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Scaler(nn.Module):
    """HeteroFL activation rescaling: compensate for the reduced width."""

    def __init__(self, rate: float):
        super().__init__()
        self.rate = float(rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / self.rate if self.training and self.rate > 0 else x


class MixerLayer(nn.Module):
    def __init__(self, seq_len: int, hidden: int, rate: float):
        super().__init__()
        self.time_norm = nn.BatchNorm1d(hidden)
        self.time_mlp = nn.Sequential(
            nn.Linear(seq_len, seq_len), nn.GELU(), nn.Linear(seq_len, seq_len))
        self.feat_norm = nn.BatchNorm1d(hidden)
        self.feat_mlp = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.scaler = Scaler(rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.time_norm(x)
        x = x + self.scaler(self.time_mlp(h))

        h = self.feat_norm(x)
        h = h.permute(0, 2, 1)
        h = self.feat_mlp(h).permute(0, 2, 1)
        return x + self.scaler(h)


class RainTSMixer(nn.Module):
    """Rainfall history [B, T, 1] -> feature vector [B, out_dim]."""

    def __init__(self, seq_len: int, out_dim: int, rate: float, layers: int = 2):
        super().__init__()
        hidden = max(int(32 * rate), 4)
        self.proj = nn.Linear(1, hidden)
        self.layers = nn.ModuleList(
            [MixerLayer(seq_len, hidden, rate) for _ in range(layers)])
        self.head = nn.Linear(hidden, max(int(out_dim), 2))
        self.scaler = Scaler(rate)

    def forward(self, rain: torch.Tensor) -> torch.Tensor:
        x = self.proj(rain).permute(0, 2, 1)          # [B, hidden, T]
        for layer in self.layers:
            x = layer(x)
        return self.scaler(self.head(x.mean(dim=2)))
