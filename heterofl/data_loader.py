"""
Dataset construction for the procedural trimodal benchmark.

Alignment is explicit and file-backed: `data/alignment.csv` lists one row per
sample with its patch path, its position in `data/series.npz`, its catchment,
and its label. Nothing is matched by glob order, and missing files raise
instead of being silently zero-padded.

Splits are catchment-grouped (`data/splits.json`), so no catchment contributes
to more than one split. Input standardisation statistics are fitted on the
training split only and then frozen.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

MODALITY_KEYS = ("img", "rain", "gauge")


class FloodBenchmark(Dataset):
    """One sample = one forecast issue for one catchment."""

    def __init__(self, data_dir: str | Path, split: str, stats: dict | None = None,
                 preload: bool = True):
        self.root = Path(data_dir)
        self.split = split

        df = pd.read_csv(self.root / "alignment.csv")
        self.splits = json.loads((self.root / "splits.json").read_text(encoding="utf-8"))
        if split not in self.splits:
            raise KeyError(f"unknown split {split!r}; have {sorted(self.splits)}")
        df = df[df.catchment_id.isin(self.splits[split])].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"split {split!r} is empty")

        self.meta = df
        self.sample_ids = df.sample_id.to_numpy()
        self.labels = torch.tensor(df.label.to_numpy(), dtype=torch.float32)
        self.targets = torch.tensor(df.horizon_peak_stage.to_numpy(), dtype=torch.float32)
        self.catchments = df.catchment_id.to_numpy()

        series = np.load(self.root / "series.npz", allow_pickle=False)
        order = pd.Series(np.arange(len(series["sample_id"])), index=series["sample_id"])
        idx = order.loc[self.sample_ids].to_numpy()
        rain = series["rain"][idx]
        gauge = series["stage"][idx]

        self.stats = stats or {
            "rain_mean": float(rain.mean()), "rain_std": float(rain.std() + 1e-6),
            "gauge_mean": float(gauge.mean()), "gauge_std": float(gauge.std() + 1e-6),
            "target_mean": float(self.targets.mean()),
            "target_std": float(self.targets.std() + 1e-6),
        }
        rain = (rain - self.stats["rain_mean"]) / self.stats["rain_std"]
        gauge = (gauge - self.stats["gauge_mean"]) / self.stats["gauge_std"]

        self.rain = torch.tensor(rain, dtype=torch.float32).unsqueeze(-1)
        self.gauge = torch.tensor(gauge, dtype=torch.float32).unsqueeze(-1)

        self.patches: torch.Tensor | None = None
        if preload:
            arr = np.stack([np.load(self.root / p) for p in df.patch])
            self.patches = torch.tensor(arr, dtype=torch.float32).permute(0, 3, 1, 2)
        else:
            self.patch_paths = (self.root / df.patch).tolist()

    def precompute_cnn_features(self, cnn_model: torch.nn.Module, device="cuda", batch_size: int = 256) -> None:
        """Precompute features through frozen CNN backbone to avoid redundant passes."""
        if self.patches is None:
            arr = np.stack([np.load(p) for p in self.patch_paths])
            self.patches = torch.tensor(arr, dtype=torch.float32).permute(0, 3, 1, 2)
        if self.patches.dim() == 4 and self.patches.size(1) == 512 and self.patches.size(2) == 2:
            return  # already precomputed

        feats = []
        with torch.no_grad():
            for i in range(0, len(self.patches), batch_size):
                batch_imgs = self.patches[i:i + batch_size].to(device)
                if batch_imgs.size(1) == 1:
                    x = batch_imgs.repeat(1, 3, 1, 1)
                elif batch_imgs.size(1) == 2:
                    x = torch.cat([batch_imgs, batch_imgs.mean(dim=1, keepdim=True)], dim=1)
                else:
                    x = batch_imgs
                feats.append(cnn_model(x).cpu())
        self.patches = torch.cat(feats)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor | str]:
        img = (self.patches[i] if self.patches is not None
               else torch.tensor(np.load(self.patch_paths[i]), dtype=torch.float32)
               .permute(2, 0, 1))
        return {
            "img": img,
            "rain": self.rain[i],
            "gauge": self.gauge[i],
            "label": self.labels[i],
            "target": self.targets[i],
            "sample_id": str(self.sample_ids[i]),
            "catchment": str(self.catchments[i]),
        }


def load_splits(data_dir: str | Path) -> dict[str, list[str]]:
    return json.loads((Path(data_dir) / "splits.json").read_text(encoding="utf-8"))


def train_stats(data_dir: str | Path) -> dict[str, float]:
    ds = FloodBenchmark(data_dir, "train", preload=False)
    return ds.stats


def _repair_small_buckets(parts: list[list[int]], min_size: int) -> None:
    """
    Move samples into buckets that the Dirichlet draw left too small.

    A low concentration (alpha = 0.2 is the usual non-IID setting) can produce
    an empty bucket, or one holding a single sample. An empty client cannot
    train at all and a single-sample client cannot form a BatchNorm batch, so
    both would silently distort the comparison. Samples are taken from the
    largest bucket, which keeps the total count and the label distribution as
    close to the draw as possible. Mutates `parts` in place.
    """
    for i, part in enumerate(parts):
        while len(part) < min_size:
            donor = max(range(len(parts)), key=lambda j: len(parts[j]))
            if len(parts[donor]) <= min_size:
                break                      # cannot repair without starving another
            part.append(parts[donor].pop())


def dirichlet_partition(labels: np.ndarray, n_clients: int, alpha: float,
                        seed: int) -> list[np.ndarray]:
    """
    Partition sample indices across clients.

    `alpha < 0` gives an IID split. Otherwise each class is split with a
    Dirichlet(alpha) draw, which is the Hsu et al. (2019) scheme; note that
    LEAF does *not* introduce this scheme.

    Every bucket is repaired to hold at least two samples when the training set
    is large enough, for the reasons in `_repair_small_buckets`.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(len(labels))
    if alpha < 0:
        rng.shuffle(idx)
        sizes = np.full(n_clients, len(idx) // n_clients)
        sizes[:len(idx) % n_clients] += 1
        return [np.sort(chunk) for chunk in np.split(idx, np.cumsum(sizes)[:-1])]

    parts: list[list[int]] = [[] for _ in range(n_clients)]
    for cls in np.unique(labels):
        cls_idx = idx[labels == cls]
        rng.shuffle(cls_idx)
        props = rng.dirichlet(np.repeat(alpha, n_clients))
        cuts = (np.cumsum(props)[:-1] * len(cls_idx)).astype(int)
        for cid, chunk in enumerate(np.split(cls_idx, cuts)):
            parts[cid].extend(chunk.tolist())

    if len(idx) >= 2 * n_clients:
        _repair_small_buckets(parts, min_size=2)
    elif len(idx) >= n_clients:
        _repair_small_buckets(parts, min_size=1)

    empty = [i for i, p in enumerate(parts) if not p]
    if empty:
        raise ValueError(
            f"cannot give every one of {n_clients} clients data from "
            f"{len(idx)} training samples")
    return [np.array(sorted(p), dtype=int) for p in parts]


def build_clients(cfg, train_ds: FloodBenchmark) -> list[dict]:
    """Attach a data partition and a tier to every client."""
    labels = train_ds.labels.numpy().astype(int)
    partitions = dirichlet_partition(labels, cfg.n_clients, cfg.alpha, cfg.seed)
    clients = []
    for row, part in zip(cfg.tier_table(), partitions):
        clients.append({**row, "indices": part, "n_samples": int(len(part))})
    return clients
