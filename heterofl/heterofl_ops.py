"""
HeteroFL & FedRolex model slicing and aggregation.

Key behaviours:

* A client only contributes the branches it actually owns.
* Width slicing on the fusion head (`fusion_norm`, `fc1`) uses modality-aligned
  slot indices `[img | rain | gauge | presence]` rather than naive prefix slicing,
  so sub-networks at rate < 1 never map time-series weights onto visual columns
  and non-image clients never overwrite image-branch columns of `fc1`.
* Rolling sub-model extraction (`roll_offset > 0` for FedRolex) rotates slice
  indices across rounds so every parameter in the global network receives updates.
* BatchNorm running statistics on `fusion_norm` are excluded unless
  `aggregate_bn=True` (preserving the static-BN ablation), while the internal
  time-series encoders (`rain_net`, `water_net`) track sample-weighted running
  statistics from clients with at least `bn_min_samples`.
* Optional server-side FedAvgM momentum (`server_momentum`) stabilizes updates
  under severe Dirichlet label skew (`alpha = 0.2`), while `stage_momentum`
  decouples regression head momentum to prevent NSE overshoot.
"""

from __future__ import annotations

import copy

import torch

HEAD = "head"
IMG = "img"
RAIN = "rain"
GAUGE = "gauge"

# parameter-name prefix -> owning branch
PREFIX_BRANCH = {
    "img_proj": IMG, "cbam": IMG, "cnn": IMG,
    "rain_net": RAIN,
    "water_net": GAUGE, "stage_head": GAUGE,
    "fusion_norm": HEAD, "fc1": HEAD, "fc2": HEAD, "classifier": HEAD,
}


def branch_of(name: str) -> str:
    for prefix, branch in PREFIX_BRANCH.items():
        if name.startswith(prefix):
            return branch
    return HEAD


def _is_trainable_branch(name: str, modalities: set[str]) -> bool:
    b = branch_of(name)
    return b == HEAD or b in modalities


def _fusion_dims(fusion_dim: int) -> tuple[int, int]:
    """Recover (img_dim, ts_dim) from `fusion_dim = img_dim + 2*ts_dim + 3`."""
    rem = max(fusion_dim - 3, 12)
    img_dim = rem // 2
    ts_dim = (rem - img_dim) // 2
    return img_dim, ts_dim


def _roll_idx(full_size: int, sub_size: int, offset: int) -> list[int]:
    if sub_size >= full_size or offset == 0:
        return list(range(sub_size))
    return [(offset + j) % full_size for j in range(sub_size)]


def _fusion_slot_map(global_dim: int, local_dim: int, roll_offset: int = 0) -> tuple[list[int], int, int] | None:
    """Return global column indices for a local fusion vector, plus local (idim, tdim)."""
    idim, tdim = _fusion_dims(local_dim)
    if local_dim == global_dim:
        return None
    g_idim, g_tdim = _fusion_dims(global_dim)
    img_cols = _roll_idx(g_idim, idim, roll_offset)
    rain_cols = [g_idim + c for c in _roll_idx(g_tdim, tdim, roll_offset)]
    gauge_cols = [g_idim + g_tdim + c for c in _roll_idx(g_tdim, tdim, roll_offset)]
    pres_cols = list(range(g_idim + 2 * g_tdim, g_idim + 2 * g_tdim + 3))
    return img_cols + rain_cols + gauge_cols + pres_cols, idim, tdim


def _fusion_col_mask(local_dim: int, modalities: set[str]) -> list[bool]:
    idim, tdim = _fusion_dims(local_dim)
    mask: list[bool] = []
    for idx in range(local_dim):
        if idx < idim:
            mask.append("img" in modalities)
        elif idx < idim + tdim:
            mask.append("rain" in modalities)
        elif idx < idim + 2 * tdim:
            mask.append("gauge" in modalities)
        else:
            mask.append(True)  # presence bits belong to shared HEAD
    return mask


def _param_indices(name: str, g_shape: tuple[int, ...], l_shape: tuple[int, ...],
                   g_fdim: int | None, roll_offset: int) -> tuple[torch.Tensor, ...]:
    """Return per-dimension global index tensors for extracting/aggregating a parameter."""
    if name == "fc1.weight" and g_fdim is not None:
        slot = _fusion_slot_map(g_fdim, int(l_shape[1]), roll_offset)
        cols = slot[0] if slot is not None else list(range(int(l_shape[1])))
        rows = _roll_idx(int(g_shape[0]), int(l_shape[0]), roll_offset)
        return torch.tensor(rows, dtype=torch.long), torch.tensor(cols, dtype=torch.long)
    if name.startswith("fusion_norm.") and name != "fusion_norm.num_batches_tracked" and g_fdim is not None:
        slot = _fusion_slot_map(g_fdim, int(l_shape[0]), roll_offset)
        cols = slot[0] if slot is not None else list(range(int(l_shape[0])))
        return (torch.tensor(cols, dtype=torch.long),)
    return tuple(torch.tensor(_roll_idx(int(gs), int(ls), roll_offset), dtype=torch.long)
                 for gs, ls in zip(g_shape, l_shape))


def extract_substate(state: dict[str, torch.Tensor],
                     target_shapes: dict[str, tuple],
                     roll_offset: int = 0) -> dict[str, torch.Tensor]:
    """Take the modality-aligned (and optionally rolling) sub-tensor of every parameter."""
    sub = {}
    g_fc1 = state.get("fc1.weight")
    g_fdim = int(g_fc1.shape[1]) if g_fc1 is not None else None

    for name, tensor in state.items():
        shape = target_shapes[name]
        if tuple(tensor.shape) == tuple(shape):
            sub[name] = tensor.detach()
        elif roll_offset == 0:
            if g_fdim is not None and name == "fc1.weight":
                slot = _fusion_slot_map(g_fdim, int(shape[1]), 0)
                if slot is not None:
                    cols = torch.tensor(slot[0], dtype=torch.long, device=tensor.device)
                    sub[name] = tensor.detach()[:shape[0], cols]
                    continue
            if g_fdim is not None and name in ("fusion_norm.weight", "fusion_norm.bias",
                                               "fusion_norm.running_mean", "fusion_norm.running_var"):
                slot = _fusion_slot_map(g_fdim, int(shape[0]), 0)
                if slot is not None:
                    cols = torch.tensor(slot[0], dtype=torch.long, device=tensor.device)
                    sub[name] = tensor.detach()[cols]
                    continue
            idx = tuple(slice(0, s) for s in shape)
            sub[name] = tensor.detach()[idx]
        else:
            idxs = [ix.to(tensor.device) for ix in _param_indices(
                name, tuple(tensor.shape), tuple(shape), g_fdim, roll_offset)]
            if len(idxs) == 1:
                sub[name] = tensor.detach()[idxs[0]]
            elif len(idxs) == 2:
                sub[name] = tensor.detach()[idxs[0].unsqueeze(1), idxs[1].unsqueeze(0)]
            else:
                sub[name] = tensor.detach()[tuple(slice(0, s) for s in shape)]
    return sub


def aggregate(global_model: torch.nn.Module,
              local_states: list[dict[str, torch.Tensor]],
              client_modalities: list[set[str]],
              aggregate_bn: bool = False,
              client_sizes: list[int] | None = None,
              bn_min_samples: int = 16,
              momentum_buf: dict[str, torch.Tensor] | None = None,
              server_momentum: float = 0.0,
              stage_momentum: float = 0.0,
              roll_offset: int = 0) -> tuple[torch.nn.Module, int]:
    """
    Federated averaging over modality-aligned (and optionally rolling) indices.

    Returns the updated model and the number of bytes uploaded by clients.
    """
    g_state = global_model.state_dict()
    active_keys = [k for k in g_state.keys() if not k.startswith("cnn.")]

    acc = {k: torch.zeros(g_state[k].shape, dtype=torch.float32, device=g_state[k].device) for k in active_keys}
    count = {k: torch.zeros(g_state[k].shape, dtype=torch.float32, device=g_state[k].device) for k in active_keys}
    uploaded = 0

    sizes = client_sizes if client_sizes is not None else [bn_min_samples] * len(local_states)
    eff_bn_min = min(bn_min_samples, max(sizes)) if sizes else bn_min_samples
    global_fdim = int(g_state["fc1.weight"].shape[1]) if "fc1.weight" in g_state else None

    for state, modalities, nsamp in zip(local_states, client_modalities, sizes):
        local_fdim = int(state["fc1.weight"].shape[1]) if "fc1.weight" in state else global_fdim
        cols_active = local_active = None
        if global_fdim is not None and local_fdim is not None:
            slot_info = _fusion_slot_map(global_fdim, local_fdim, roll_offset)
            cols_list = slot_info[0] if slot_info is not None else list(range(local_fdim))
            mask_list = _fusion_col_mask(local_fdim, modalities)
            col_mask = torch.tensor(mask_list, dtype=torch.bool)
            cols_active = torch.tensor(cols_list, dtype=torch.long)[col_mask]
            local_active = torch.arange(local_fdim, dtype=torch.long)[col_mask]

        for name, tensor in state.items():
            if name not in acc:
                continue
            if name.endswith("num_batches_tracked"):
                continue
            if branch_of(name) == IMG and name.startswith("cnn."):
                continue

            is_bn_stat = name.endswith("running_mean") or name.endswith("running_var")
            if is_bn_stat:
                if name.startswith("fusion_norm") and not aggregate_bn:
                    continue
                if nsamp < eff_bn_min:
                    continue

            t = tensor.detach().float().to(acc[name].device)
            if name == "fc1.weight" and cols_active is not None:
                h = t.shape[0]
                rows = torch.tensor(_roll_idx(int(acc[name].shape[0]), h, roll_offset),
                                    dtype=torch.long, device=t.device)
                ca = cols_active.to(t.device)
                la = local_active.to(t.device)
                acc[name][rows.unsqueeze(1), ca.unsqueeze(0)] += t[:, la]
                count[name][rows.unsqueeze(1), ca.unsqueeze(0)] += 1.0
                uploaded += t.numel() * tensor.element_size()
                continue
            if name.startswith("fusion_norm.") and cols_active is not None and name != "fusion_norm.num_batches_tracked":
                ca = cols_active.to(t.device)
                la = local_active.to(t.device)
                w = float(nsamp) if is_bn_stat else 1.0
                acc[name][ca] += t[la] * w
                count[name][ca] += w
                uploaded += t.numel() * tensor.element_size()
                continue

            if not _is_trainable_branch(name, modalities):
                continue

            w = float(nsamp) if is_bn_stat else 1.0
            if roll_offset == 0 or tuple(t.shape) == tuple(acc[name].shape):
                idx = tuple(slice(0, s) for s in t.shape)
                acc[name][idx] += t * w
                count[name][idx] += w
            else:
                idxs = [ix.to(t.device) for ix in _param_indices(
                    name, tuple(acc[name].shape), tuple(t.shape), global_fdim, roll_offset)]
                if len(idxs) == 1:
                    acc[name][idxs[0]] += t * w
                    count[name][idxs[0]] += w
                elif len(idxs) == 2:
                    acc[name][idxs[0].unsqueeze(1), idxs[1].unsqueeze(0)] += t * w
                    count[name][idxs[0].unsqueeze(1), idxs[1].unsqueeze(0)] += w
                else:
                    idx = tuple(slice(0, s) for s in t.shape)
                    acc[name][idx] += t * w
                    count[name][idx] += w
            uploaded += t.numel() * tensor.element_size()

    new_state = {}
    for name, value in g_state.items():
        if name in count and (count[name] > 0).any():
            mask = count[name] > 0
            avg = value.clone().float()
            avg[mask] = acc[name][mask] / count[name][mask]
            is_bn_stat = name.endswith("running_mean") or name.endswith("running_var")
            mom = stage_momentum if name.startswith("stage_head.") else server_momentum
            if mom > 0.0 and momentum_buf is not None and not is_bn_stat:
                delta = avg - value.float()
                if name not in momentum_buf:
                    momentum_buf[name] = delta.clone()
                else:
                    momentum_buf[name] = mom * momentum_buf[name] + delta
                new_state[name] = (value.float() + momentum_buf[name]).to(value.dtype)
            else:
                new_state[name] = avg.to(value.dtype)
        else:
            new_state[name] = value

    global_model.load_state_dict(new_state)
    return global_model, uploaded


def deepcopy_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return copy.deepcopy(model.state_dict())
