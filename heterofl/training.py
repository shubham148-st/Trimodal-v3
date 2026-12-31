"""
Local training, modality masking and evaluation.

Key differences from the submitted pipeline:

* Evaluation on a client uses a held-out local split, never the loader it just
  trained on (the source of the 98-100% "local accuracy paradox").
* Decision thresholds are chosen on the validation split and applied to test.
* Modality dropout is actually implemented, with at least one modality kept.
* Predictions are returned per sample so that every metric in the paper can be
  recomputed from a saved file.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler, Subset

from .losses import build_loss
from .metrics import binary_metrics

MODALITIES = ("img", "rain", "gauge")


# --------------------------------------------------------------------------
# modality masking
# --------------------------------------------------------------------------
def sample_modalities(available: tuple[str, ...], p: float, scheme: str,
                      rng: np.random.Generator) -> tuple[str, ...]:
    """
    Choose the modalities present for one forward pass.

    `subset`      with probability p a uniformly chosen non-empty proper subset
                  is used, so p is the probability of losing at least one
                  modality.
    `independent` each modality is dropped independently with probability p,
                  resampling until at least one remains (the reviewer's point
                  that independent 50% masking leaves all three off 12.5% of
                  the time).
    """
    available = tuple(available)
    if p <= 0.0 or len(available) == 1:
        return available

    if scheme == "independent":
        while True:
            keep = tuple(m for m in available if rng.random() >= p)
            if keep:
                return keep

    if rng.random() >= p:
        return available
    k = int(rng.integers(1, len(available)))
    return tuple(rng.choice(np.array(available), size=k, replace=False).tolist())


def _forward(model, batch, modalities):
    dev = next(model.parameters()).device
    img = batch["img"].to(dev, non_blocking=True) if "img" in modalities and "img" in batch and batch["img"] is not None else None
    rain = batch["rain"].to(dev, non_blocking=True) if "rain" in modalities and "rain" in batch and batch["rain"] is not None else None
    gauge = batch["gauge"].to(dev, non_blocking=True) if "gauge" in modalities and "gauge" in batch and batch["gauge"] is not None else None
    return model(img, rain, gauge)


# --------------------------------------------------------------------------
# local training
# --------------------------------------------------------------------------
def local_train(model: nn.Module, loader: DataLoader, cfg, rng: np.random.Generator,
                modalities: tuple[str, ...],
                proximal: dict[str, torch.Tensor] | None = None,
                logit_bias: float = 0.0) -> float:
    """
    Train one client for `cfg.local_epochs` passes over its own data.

    `proximal` is the client's starting point, used only by FedProx to add the
    mu/2 * ||w - w_start||^2 penalty that defines the method. Without it the
    "FedProx" baseline would be plain FedAvg with a different name.
    `logit_bias` implements FedLC prior debiasing across skewed clients.
    """
    model.train()
    dev = next(model.parameters()).device
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = build_loss(cfg.loss, cfg.focal_alpha, cfg.focal_gamma).to(dev)
    mu = float(getattr(cfg, "fedprox_mu", 0.0))
    cons_w = float(getattr(cfg, "consistency_weight", 0.0))

    total, steps = 0.0, 0
    for _ in range(cfg.local_epochs):
        for batch in loader:
            mods = sample_modalities(modalities, cfg.modality_dropout,
                                     cfg.masking, rng)
            logits, stage = _forward(model, batch, mods)
            loss = criterion(logits + logit_bias, batch["label"].to(dev, non_blocking=True))
            if stage is not None and "gauge" in mods:
                target = ((batch["target"].to(dev, non_blocking=True) - cfg.target_mean) / cfg.target_std)
                loss = loss + cfg.stage_weight * F.mse_loss(stage, target)
            if cons_w > 0.0 and cfg.modality_dropout > 0.0 and len(mods) < len(modalities):
                with torch.no_grad():
                    t_logits, _ = _forward(model, batch, modalities)
                    t_prob = torch.sigmoid(t_logits)
                loss = loss + cons_w * F.binary_cross_entropy_with_logits(logits, t_prob)
            if proximal is not None and mu > 0.0:
                prox = None
                for name, p in named:
                    ref = proximal[name]
                    term = (p - ref).pow(2).sum()
                    prox = term if prox is None else prox + term
                loss = loss + 0.5 * mu * prox
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            total += float(loss.item())
            steps += 1
    return total / max(steps, 1)


# --------------------------------------------------------------------------
# inference
# --------------------------------------------------------------------------
@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader,
            modalities: tuple[str, ...] = MODALITIES) -> dict[str, np.ndarray]:
    model.eval()
    probs, stages, labels, targets = [], [], [], []
    sids, catchments = [], []
    for batch in loader:
        logits, stage = _forward(model, batch, modalities)
        probs.append(torch.sigmoid(logits))
        stages.append(stage if stage is not None else torch.zeros_like(logits))
        labels.append(batch["label"])
        targets.append(batch["target"])
        if "sample_id" in batch:
            sids.extend(batch["sample_id"])
        if "catchment" in batch:
            catchments.extend(batch["catchment"])
    return dict(prob=torch.cat(probs).cpu().numpy(),
                stage=torch.cat(stages).cpu().numpy(),
                label=torch.cat(labels).cpu().numpy(),
                target=torch.cat(targets).cpu().numpy(),
                sample_id=np.array(sids), catchment=np.array(catchments))


@torch.no_grad()
def predict_mc(model: nn.Module, loader: DataLoader, passes: int = 30,
               modalities: tuple[str, ...] = MODALITIES) -> dict[str, np.ndarray]:
    """
    Monte Carlo dropout: mean and variance over stochastic passes.

    Labels, targets and ids are collected once; probabilities and stage
    estimates are accumulated across all passes, so every returned array has
    the length of the evaluation set.
    """
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    prob_sum = prob_sq = stage_sum = None
    labels, targets, sids, catchments = [], [], [], []

    for p in range(passes):
        probs, stages = [], []
        for batch in loader:
            logits, stage = _forward(model, batch, modalities)
            probs.append(torch.sigmoid(logits))
            stages.append(stage if stage is not None else torch.zeros_like(logits))
            if p == 0:
                labels.append(batch["label"])
                targets.append(batch["target"])
                if "sample_id" in batch:
                    sids.extend(batch["sample_id"])
                if "catchment" in batch:
                    catchments.extend(batch["catchment"])
        pr = torch.cat(probs)
        st = torch.cat(stages)
        prob_sum = pr if prob_sum is None else prob_sum + pr
        prob_sq = (pr ** 2) if prob_sq is None else prob_sq + (pr ** 2)
        stage_sum = st if stage_sum is None else stage_sum + st

    mean = (prob_sum / passes).cpu().numpy()
    var = torch.clamp(prob_sq / passes - (prob_sum / passes) ** 2, min=0.0).cpu().numpy()
    stage_avg = (stage_sum / passes).cpu().numpy()
    return dict(prob=mean, var=var, stage=stage_avg,
                label=torch.cat(labels).cpu().numpy(),
                target=torch.cat(targets).cpu().numpy(),
                sample_id=np.array(sids), catchment=np.array(catchments),
                passes=np.array([passes]))


def loader_for(dataset, indices: np.ndarray, batch_size: int,
               shuffle: bool) -> DataLoader:
    """
    DataLoader over a subset of `dataset`.

    The batch size is capped by the subset size and, when shuffling, a merged
    batch sampler guarantees no batch of one: the time-series branches contain
    BatchNorm, which cannot compute batch statistics from a single sample.
    """
    n = len(indices)
    if n == 0:
        raise ValueError("empty client partition")
    bs = max(1, min(batch_size, n))
    subset = Subset(dataset, indices.tolist())
    pin = torch.cuda.is_available()
    if not shuffle:
        return DataLoader(subset, batch_size=bs, shuffle=False,
                          drop_last=False, num_workers=0, pin_memory=pin)
    return DataLoader(subset, batch_sampler=_MergedBatchSampler(n, bs),
                      num_workers=0, pin_memory=pin)


class _MergedBatchSampler(Sampler[list[int]]):
    """Shuffle, then batch; a trailing batch of one is merged into the previous."""

    def __init__(self, n: int, batch_size: int, seed: int = 0):
        self.n = n
        self.batch_size = max(2, batch_size)
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        order = torch.randperm(self.n, generator=self.generator).tolist()
        batches = [order[i:i + self.batch_size]
                   for i in range(0, self.n, self.batch_size)]
        if len(batches) > 1 and len(batches[-1]) == 1:
            last = batches.pop()
            batches[-1].extend(last)
        for b in batches:
            if len(b) >= 2:
                yield b

    def __len__(self) -> int:
        full, rest = divmod(self.n, self.batch_size)
        if rest == 0:
            return full
        return full if rest == 1 and full > 0 else full + 1


def eval_threshold(y_true, y_prob, metric: str = "f1") -> float:
    from .metrics import choose_threshold
    return choose_threshold(y_true, y_prob, metric=metric)


def score(y_true, y_prob, threshold: float) -> dict[str, float]:
    return binary_metrics(y_true, y_prob, threshold)
