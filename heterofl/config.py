"""
Experiment configuration.

One dataclass holds everything that defines a run. Every run writes its config
to disk next to its metrics, so a result can always be traced back to the exact
settings that produced it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Literal

import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# A client tier: (rate, available modalities, how many clients)
TIERS: list[tuple[float, tuple[str, ...], int]] = [
    (1.0, ("img", "rain", "gauge"), 6),   # municipal gateways
    (0.5, ("rain", "gauge"), 8),          # gauge stations
    (0.5, ("rain",), 6),                  # rain-only nodes
]


@dataclass
class Config:
    # ---- data ----
    data_dir: str = "data"
    regime: str = "medium"

    # ---- federation ----
    setting: Literal[
        "centralized", "local_only", "fedavg_full", "fedavg_half",
        "fedprox", "heterofl", "heterofl_moddrop", "fjord", "fedrolex",
        "fl_img", "fl_rain", "fl_gauge",
    ] = "heterofl_moddrop"
    n_clients: int = 20
    alpha: float = 0.2                 # Dirichlet concentration; -1 = IID
    tiers: list = field(default_factory=lambda: [list(t) for t in TIERS])
    participation: float = 1.0         # fraction of clients per round
    rounds: int = 50
    local_epochs: int = 2
    batch_size: int = 32
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    fedprox_mu: float = 0.01
    server_momentum: float = 0.7       # FedAvgM momentum (0 = plain FedAvg)
    stage_momentum: float = 0.0        # keep 0 on stage_head regression to prevent overshoot
    bn_min_samples: int = 16           # min client samples for encoder BN stats
    fedlc_tau: float = 0.5             # FedLC client label-prior logit debiasing (0 = off)

    # ---- model ----
    pretrained: bool = True
    img_size: int = 64
    fusion_norm: Literal["layernorm", "batchnorm", "none"] = "layernorm"
    aggregate_bn: bool = False
    cbam: bool = True
    backbone_trainable: bool = False

    # ---- robustness ----
    modality_dropout: float = 0.0      # 0 = off
    masking: Literal["subset", "independent"] = "subset"
    consistency_weight: float = 0.15   # Modality-Consistent Dropout distillation weight (0 = off)

    # ---- loss / threshold ----
    loss: Literal["focal", "wce", "ce"] = "focal"
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    threshold_metric: Literal["f1", "csi"] = "f1"
    stage_weight: float = 0.05
    target_mean: float = 0.0
    target_std: float = 1.0

    # ---- bookkeeping ----
    seed: int = 0
    run_name: str = "run"
    out_dir: str = "runs"
    num_threads: int = 0               # 0 = leave torch default
    skip_existing: bool = False        # resume a study without redoing finished runs

    def key(self) -> str:
        """Stable, filesystem-safe identifier for this configuration."""
        import hashlib
        skip = {"run_name", "out_dir", "num_threads", "skip_existing"}
        if self.setting in ("centralized", "local_only"):
            skip |= {"server_momentum", "stage_momentum", "bn_min_samples", "fedlc_tau", "consistency_weight"}
        parts = [f"{k}={v}" for k, v in asdict(self).items() if k not in skip]
        raw = "|".join(parts).replace(" ", "")
        digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:10]
        return f"{self.run_name}__{digest}"

    def save(self, path: Path) -> None:
        payload = asdict(self)
        payload["device"] = str(DEVICE)
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    def tier_table(self) -> list[dict]:
        specs = [(float(r), tuple(m), int(c)) for r, m, c in self.tiers]
        total = sum(c for _, _, c in specs)
        counts = [max(1, round(c / total * self.n_clients)) for _, _, c in specs]
        while sum(counts) > self.n_clients:
            counts[int(np.argmax(counts))] -= 1
        while sum(counts) < self.n_clients:
            counts[int(np.argmax(counts))] += 1

        rows, cid = [], 0
        for (rate, mods, _), count in zip(specs, counts):
            for _ in range(count):
                rows.append({"client_id": f"c{cid:02d}", "rate": rate,
                             "modalities": list(mods)})
                cid += 1
        return rows
