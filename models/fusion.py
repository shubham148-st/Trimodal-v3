"""
TriModalFloodNet: three-branch, width-sliceable fusion model.

Design changes relative to the submitted version:

* The ResNet-18 backbone is frozen and runs **only on clients that hold the
  visual modality**. It is never sliced, because a gauge microcontroller
  cannot host it; width slicing applies to the fusion head and the two
  time-series branches, which is what a constrained node actually runs.
* CBAM is the real two-stage module (channel then spatial), not spatial only.
* Missing modalities are encoded explicitly: each branch contributes a feature
  vector plus a presence bit, so "absent" is distinguishable from "zero".
* The fusion head normalises with LayerNorm by default. BatchNorm is available
  for the static-BN ablation, and the server decides whether its statistics
  participate in aggregation.
* NARX emits a sliced feature vector rather than a scalar, and an auxiliary
  regression head predicts peak stage in the forecast horizon (used for NSE).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models

from .cnn import CBAM
from .narx import WaterNARX
from .tsmixer import RainTSMixer

IMG_BACKBONE_DIM = 512


def _norm(kind: str, dim: int) -> nn.Module:
    if kind == "layernorm":
        return nn.LayerNorm(dim)
    if kind == "batchnorm":
        return nn.BatchNorm1d(dim)
    return nn.Identity()


class TriModalFloodNet(nn.Module):
    def __init__(self, rate: float = 1.0, seq_len: int = 24,
                 fusion_norm: str = "layernorm", use_cbam: bool = True,
                 pretrained: bool = True, backbone_trainable: bool = False,
                 img_dim: int = 64, ts_dim: int = 32):
        super().__init__()
        self.rate = float(rate)
        self.seq_len = seq_len
        self.use_cbam = use_cbam

        self.img_dim = max(int(img_dim * rate), 4)
        self.ts_dim = max(int(ts_dim * rate), 4)

        # ---- visual branch (gateway clients only) ----
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        self.pretrained_loaded = False
        try:
            resnet = tv_models.resnet18(weights=weights)
            self.pretrained_loaded = bool(pretrained)
        except Exception as exc:            # offline, or the download failed
            # A frozen *random* backbone is not a usable image encoder, so this
            # must be visible rather than silent: it is recorded in the run
            # config and reported by `aggregate_results`.
            print(f"[warn] could not load pretrained ResNet-18 weights ({exc}); "
                  f"the visual branch will be frozen at random initialisation "
                  f"and its features carry no ImageNet transfer")
            resnet = tv_models.resnet18(weights=None)
        self.cnn = nn.Sequential(*list(resnet.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.cbam = CBAM(IMG_BACKBONE_DIM) if use_cbam else nn.Identity()
        self.img_proj = nn.Linear(IMG_BACKBONE_DIM, self.img_dim)

        for p in self.cnn.parameters():
            p.requires_grad = backbone_trainable and p.requires_grad
        self.backbone_trainable = backbone_trainable
        if not backbone_trainable:
            self.cnn.eval()

        # ---- time-series branches ----
        self.rain_net = RainTSMixer(seq_len, self.ts_dim, rate)
        self.water_net = WaterNARX(seq_len, self.ts_dim, rate)

        # +3 presence bits (img, rain, gauge)
        fusion_dim = self.img_dim + self.ts_dim + self.ts_dim + 3
        self.fusion_norm = _norm(fusion_norm, fusion_dim)
        hidden = max(fusion_dim // 2, 8)
        self.fc1 = nn.Linear(fusion_dim, hidden)
        self.drop1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden, hidden)
        self.drop2 = nn.Dropout(0.3)
        self.classifier = nn.Linear(hidden, 1)
        self.stage_head = nn.Linear(self.ts_dim, 1)

    # ------------------------------------------------------------------
    def train(self, mode: bool = True):
        super().train(mode)
        # a frozen backbone keeps its own BN statistics and stays in eval mode
        if not getattr(self, "backbone_trainable", False):
            self.cnn.eval()
        return self

    def forward(self, img=None, rain=None, gauge=None):
        ref = next(x for x in (img, rain, gauge) if x is not None)
        device = next(self.parameters()).device
        if img is not None and img.device != device:
            img = img.to(device)
        if rain is not None and rain.device != device:
            rain = rain.to(device)
        if gauge is not None and gauge.device != device:
            gauge = gauge.to(device)
        b = ref.size(0)

        # ---- visual ----
        if img is not None:
            if img.dim() == 4 and img.size(1) == IMG_BACKBONE_DIM and img.size(2) == 2 and img.size(3) == 2:
                feats_map = img
            else:
                if img.size(1) == 1:
                    x = img.repeat(1, 3, 1, 1)
                elif img.size(1) == 2:
                    x = torch.cat([img, img.mean(dim=1, keepdim=True)], dim=1)
                else:
                    x = img
                if self.backbone_trainable:
                    feats_map = self.cnn(x)
                else:
                    with torch.no_grad():
                        feats_map = self.cnn(x)
            if self.use_cbam:
                feats_map = self.cbam(feats_map)
            v_img = self.img_proj(self.pool(feats_map).flatten(1))
            p_img = torch.ones(b, 1, device=device)
        else:
            v_img = torch.zeros(b, self.img_dim, device=device)
            p_img = torch.zeros(b, 1, device=device)

        # ---- rainfall ----
        if rain is not None:
            v_rain = self.rain_net(rain)
            p_rain = torch.ones(b, 1, device=device)
        else:
            v_rain = torch.zeros(b, self.ts_dim, device=device)
            p_rain = torch.zeros(b, 1, device=device)

        # ---- gauge (endogenous) with rainfall as exogenous input ----
        if gauge is not None:
            v_gauge = self.water_net(gauge, rain if rain is not None
                                     else torch.zeros_like(gauge))
            stage = self.stage_head(v_gauge).squeeze(-1)
            p_gauge = torch.ones(b, 1, device=device)
        else:
            v_gauge = torch.zeros(b, self.ts_dim, device=device)
            stage = torch.zeros(b, device=device)
            p_gauge = torch.zeros(b, 1, device=device)

        z = torch.cat([v_img, v_rain, v_gauge, p_img, p_rain, p_gauge], dim=1)
        z = self.fusion_norm(z)
        z = self.drop1(torch.nn.functional.gelu(self.fc1(z)))
        z = self.drop2(torch.nn.functional.gelu(self.fc2(z)))
        return self.classifier(z).squeeze(-1), stage
