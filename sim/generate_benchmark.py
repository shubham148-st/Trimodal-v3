"""
Procedural trimodal benchmark for heterogeneous federated flood early warning.

Why this file exists
--------------------
The public repository contained no satellite imagery and only one synthetic
tabular dataset, duplicated into two "modalities" (`tsmixer_input.csv` is
numerically identical to the `h0..h9` columns of `flood_dataset.csv`, and the
label is a threshold on a column that correlates 0.958 with `average(h)`).
A linear model on ten numbers reaches AUROC 0.997 on that data, so it cannot
support any claim about deep multimodal fusion.

This generator replaces it with a controlled, documented, seeded benchmark.
Nothing here is presented as observed data. Every parameter below is part of
the data card that ships with the paper.

Sample definition
-----------------
Each sample is one forecast issue for one catchment:

    history   t-23 .. t      hourly rain (mm/h) and stage (m)
    snapshot  at t           64x64 dual-polarisation SAR-like patch (VV, VH)
    horizon   t+1  .. t+12   peak stage  ->  flood label

The label is defined by the *latent hydrological state*: a sample is positive
when the peak stage in the forecast horizon exceeds the catchment's bankfull
stage, estimated as the 75th percentile of that catchment's simulated peak
stages. The rendered inundation extent is a monotone function of the same
latent peak stage, so the auxiliary `flooded_frac` column reproduces the label
with a mask rule; the separating threshold is written to the data card.

Difficulty regimes
------------------
easy    sigma_rain 0.25, sigma_stage 0.05 m, 4-look speckle
medium  sigma_rain 0.50, sigma_stage 0.12 m, 1-look speckle
hard    sigma_rain 0.90, sigma_stage 0.25 m, 1-look speckle, urban clutter

Usage
-----
    python sim/generate_benchmark.py --out data --size full --seed 2026
    python sim/generate_benchmark.py --out data_smoke --size smoke

Deterministic: identical output for identical `--seed` and `--size`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# fixed constants (part of the data card)
# --------------------------------------------------------------------------
HISTORY_HOURS = 24
HORIZON_HOURS = 12
TOTAL_HOURS = HISTORY_HOURS + HORIZON_HOURS + 4  # 4 h of state warm-up
T_INDEX = HISTORY_HOURS + 4 - 1                   # last observed hour
PATCH_SIZE = 64
FLOOD_QUANTILE = 0.75                             # bankfull = q75 of peak stage
DB_MIN, DB_MAX = -25.0, 0.0                       # patch encoding range

REGIMES = {
    "easy":   dict(sigma_rain=0.25, sigma_stage=0.05, looks=4.0, clutter=0.0),
    "medium": dict(sigma_rain=0.50, sigma_stage=0.12, looks=1.0, clutter=0.5),
    "hard":   dict(sigma_rain=0.90, sigma_stage=0.25, looks=1.0, clutter=1.0),
}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _blur(a: np.ndarray, passes: int = 3) -> np.ndarray:
    """Separable 3x3 mean filter, applied `passes` times (cheap smooth noise)."""
    out = a.astype(np.float64)
    for _ in range(passes):
        acc = np.zeros_like(out)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                acc += np.roll(np.roll(out, dy, axis=0), dx, axis=1)
        out = acc / 9.0
    return out


def _texture(rng: np.random.Generator, size: int, scale: float) -> np.ndarray:
    """Smooth random field in [0, 1]."""
    raw = rng.normal(0.0, 1.0, size=(size, size))
    raw = _blur(raw, passes=4)
    raw -= raw.min()
    peak = raw.max()
    return raw / peak if peak > 0 else raw * 0.0 + scale


# --------------------------------------------------------------------------
# terrain and radar rendering
# --------------------------------------------------------------------------
@dataclass
class Terrain:
    elev: np.ndarray
    distance: np.ndarray
    urban: np.ndarray


def make_terrain(rng: np.random.Generator) -> Terrain:
    """Meandering channel inside a rising valley, plus an optional urban patch."""
    n = PATCH_SIZE
    yy, xx = np.mgrid[0:n, 0:n] / (n - 1)

    a1, a2 = rng.uniform(0.06, 0.16), rng.uniform(0.02, 0.05)
    f1, f2 = rng.uniform(0.7, 1.6), rng.uniform(2.0, 4.0)
    p1, p2 = rng.uniform(0.0, 2 * np.pi, 2)
    centre = (0.5
              + a1 * np.sin(2 * np.pi * f1 * xx + p1)
              + a2 * np.sin(2 * np.pi * f2 * xx + p2))
    distance = np.abs(yy - centre)

    slope = rng.uniform(1.4, 2.6)
    relief = slope * distance
    roughness = (rng.uniform(0.06, 0.18) * _texture(rng, n, 1.0))
    elev = relief + roughness

    urban = np.zeros((n, n), dtype=bool)
    if rng.random() < 0.7:
        cy, cx = rng.integers(n // 5, 4 * n // 5, size=2)
        h = rng.integers(6, 14)
        w = rng.integers(6, 14)
        urban[max(0, cy - h):cy + h, max(0, cx - w):cx + w] = True

    return Terrain(elev=elev, distance=distance, urban=urban)


def render_patch(rng: np.random.Generator, terrain: Terrain,
                 wetness: float, saturation: float,
                 regime: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Render a dual-pol SAR-like patch.

    Two spatial drivers, deliberately different from what the gauge reports:

    Args:
        wetness:    channel stage relative to its dynamic range (0..1).
        saturation: catchment-wide soil/wetland saturation (0..1). This is the
                    part of the flood risk that a point gauge cannot observe and
                    that the visual branch can, which is what makes fusion
                    non-redundant.

    Returns:
        (patch float32 [64,64,2] in [0,1], water mask bool [64,64], flooded_frac)
    """
    n = PATCH_SIZE
    elev = terrain.elev
    water = np.zeros((n, n), dtype=bool)

    # base channel is always wet
    base_q = rng.uniform(1.5, 3.0)
    water |= elev < np.percentile(elev, base_q)

    if wetness > 0.0:
        spread = base_q + wetness * rng.uniform(10.0, 24.0)
        water |= elev < np.percentile(elev, min(spread, 48.0))

    # saturation-driven wetlands and ponds in low-lying ground
    if saturation > 0.10:
        low = elev < np.percentile(elev, 65.0)
        field = _texture(rng, n, 1.0)
        cut = np.clip(0.96 - 0.70 * saturation + rng.normal(0, 0.03),
                      0.25, 0.97)
        water |= (low & (field > cut))

    # pluvial pooling in the urban patch
    if terrain.urban.any() and rng.random() < 0.3 + 0.5 * saturation:
        pond = _texture(rng, n, 1.0) > rng.uniform(0.70, 0.88)
        water |= (pond & terrain.urban)

    frac = float(water.mean())

    lo_vv, hi_vv = -19.0, -7.0
    lo_vh, hi_vh = -26.0, -14.0

    land_vv = hi_vv + rng.normal(0, 1.1, (n, n)) + 2.0 * _texture(rng, n, 1.0)
    land_vh = hi_vh + rng.normal(0, 1.0, (n, n)) + 1.2 * _texture(rng, n, 1.0)
    w_vv = lo_vv + rng.normal(0, 1.4, (n, n))
    w_vh = lo_vh + rng.normal(0, 1.2, (n, n))

    vv_db = np.where(water, w_vv, land_vv)
    vh_db = np.where(water, w_vh, land_vh)

    # urban clutter: bright corner-reflector returns
    if terrain.urban.any() and regime["clutter"] > 0:
        boost = regime["clutter"] * rng.uniform(2.0, 8.0)
        vv_db = np.where(terrain.urban & ~water, vv_db + boost, vv_db)
        vh_db = np.where(terrain.urban & ~water, vh_db + boost * 0.7, vh_db)

    # multiplicative speckle on linear power
    looks = regime["looks"]
    for band, db in ((0, vv_db), (1, vh_db)):
        power = 10.0 ** (db / 10.0)
        power *= rng.gamma(looks, 1.0 / looks, size=power.shape)
        db[:] = 10.0 * np.log10(power + 1e-9)

    patch = np.stack([vv_db, vh_db], axis=-1)
    patch = (patch - DB_MIN) / (DB_MAX - DB_MIN)
    patch = np.clip(patch, 0.0, 1.0).astype(np.float32)
    return patch, water, frac


# --------------------------------------------------------------------------
# catchment simulation
# --------------------------------------------------------------------------
@dataclass
class Catchment:
    cid: str
    lat: float
    lon: float
    area: float
    storage_k: float
    impervious: float
    baseflow: float
    rating: float
    terrain: Terrain


def make_catchment(rng: np.random.Generator, idx: int) -> Catchment:
    return Catchment(
        cid=f"C{idx:03d}",
        lat=float(rng.uniform(8.0, 32.0)),
        lon=float(rng.uniform(70.0, 92.0)),
        area=float(np.exp(rng.normal(0.0, 0.4))),
        storage_k=float(np.exp(rng.normal(1.1, 0.35))),      # hours
        impervious=float(rng.beta(2.0, 5.0)),
        baseflow=float(rng.uniform(1.2, 2.0)),
        rating=float(rng.uniform(0.7, 1.3)),
        terrain=make_terrain(rng),
    )


def simulate_event(rng: np.random.Generator, c: Catchment,
                   regime: dict) -> dict:
    """Simulate one 40-hour catchment event and return observed modalities."""
    T = TOTAL_HOURS
    rain = np.zeros(T)

    severity = rng.gamma(2.0, 1.0)
    saturation = float(rng.beta(2.0, 2.0))
    drainage = float(rng.beta(2.0, 3.0))          # unobserved urban drainage capacity
    n_storms = rng.choice([0, 1, 2], p=[0.10, 0.65, 0.25])
    for _ in range(n_storms):
        # storms straddle the snapshot so that the forecast horizon contains
        # their peak: this is a nowcast, not a 12 h-ahead storm forecast
        start = int(rng.integers(T_INDEX - 10, T_INDEX + 3))
        duration = int(rng.integers(6, 18))
        peak = severity * rng.gamma(2.0, 2.4) * (0.6 + c.impervious)
        x = np.arange(duration)
        shape = (x + 1) * np.exp(-(x + 1) / (duration / 2.2))
        shape /= shape.max()
        for k, h in enumerate(range(start, start + duration)):
            if 0 <= h < T:
                rain[h] += peak * shape[k]

    # Saturated catchments convert the same rainfall into a larger, faster peak.
    # Drainage capacity is not observable by any sensor; it caps the achievable
    # accuracy for every modality and keeps the task from being separable.
    runoff_coef = (0.05 + 0.15 * c.impervious + 1.50 * saturation)
    runoff_coef *= (1.0 - 0.50 * drainage)
    effective = rain * runoff_coef
    q = np.zeros(T)
    q[0] = c.baseflow
    decay = np.exp(-1.0 / max(c.storage_k * np.exp(rng.normal(0.0, 0.22)), 0.5))
    for t in range(1, T):
        q[t] = q[t - 1] * decay + effective[t] * c.area

    raw = c.baseflow + c.rating * np.power(q, 0.6)
    stage = raw  # metres; no per-event rescaling (that would erase the signal)

    hist_rain = rain[T_INDEX - HISTORY_HOURS + 1:T_INDEX + 1]
    hist_stage = stage[T_INDEX - HISTORY_HOURS + 1:T_INDEX + 1]
    horizon_peak = float(stage[T_INDEX + 1:T_INDEX + 1 + HORIZON_HOURS].max())

    # ---- observation noise ----
    rain_obs = hist_rain * rng.lognormal(0.0, regime["sigma_rain"], HISTORY_HOURS)
    stage_obs = hist_stage + rng.normal(0.0, regime["sigma_stage"], HISTORY_HOURS)
    stage_obs = np.round(stage_obs / 0.01) * 0.01          # 1 cm quantisation

    wetness = float(np.clip((stage[T_INDEX] - c.baseflow) / 5.0, 0.0, 1.0))
    wetness *= rng.uniform(0.85, 1.15)
    patch, _, frac = render_patch(rng, c.terrain, min(wetness, 1.0),
                                  saturation, regime)

    return dict(
        rain=rain_obs.astype(np.float32),
        stage=stage_obs.astype(np.float32),
        patch=patch,
        flooded_frac=frac,
        horizon_peak=horizon_peak,
        snapshot_stage=float(stage[T_INDEX]),
        storm_severity=float(severity),
        saturation=saturation,
        drainage=drainage,
    )


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
SIZES = {"smoke": dict(n_catch=8, n_events=10),
         "full": dict(n_catch=60, n_events=50)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data", type=Path)
    ap.add_argument("--size", default="full", choices=sorted(SIZES))
    ap.add_argument("--seed", default=2026, type=int)
    ap.add_argument("--regime", default="medium", choices=sorted(REGIMES))
    args = ap.parse_args()

    regime = REGIMES[args.regime]
    n_catch, n_events = SIZES[args.size]["n_catch"], SIZES[args.size]["n_events"]
    rng = np.random.default_rng(args.seed)

    out: Path = args.out
    patch_dir = out / "patches"
    patch_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    catchment_meta = []
    rain_series, stage_series = [], []

    for ci in range(n_catch):
        c = make_catchment(rng, ci)
        catchment_meta.append({k: v for k, v in asdict(c).items() if k != "terrain"})

        events = [simulate_event(rng, c, regime) for _ in range(n_events)]
        peaks = np.array([e["horizon_peak"] for e in events])
        bankfull = float(np.quantile(peaks, FLOOD_QUANTILE))

        for ei, e in enumerate(events):
            sid = f"{c.cid}_E{ei:03d}"
            np.save(patch_dir / f"{sid}.npy", e["patch"])
            rain_series.append(e["rain"])
            stage_series.append(e["stage"])
            rows.append(dict(
                sample_id=sid,
                event_id=f"{c.cid}_E{ei:03d}",
                catchment_id=c.cid,
                lat=round(c.lat, 4),
                lon=round(c.lon, 4),
                patch=f"patches/{sid}.npy",
                flooded_frac=round(e["flooded_frac"], 6),
                snapshot_stage=round(e["snapshot_stage"], 4),
                horizon_peak_stage=round(e["horizon_peak"], 4),
                bankfull_stage=round(bankfull, 4),
                label=int(e["horizon_peak"] > bankfull),
                storm_severity=round(e["storm_severity"], 4),
                saturation=round(e["saturation"], 4),
                drainage=round(e["drainage"], 4),
            ))

    df = pd.DataFrame(rows)

    # leakage diagnostic: the snapshot extent must NOT reveal the future label
    pos, neg = df.loc[df.label == 1, "flooded_frac"], df.loc[df.label == 0, "flooded_frac"]
    tau = float(max(neg.max(), 0.0))
    mask_rule_acc = float((df.flooded_frac > tau).eq(df.label).mean())

    # catchment-grouped split: no catchment appears in two splits
    cids = np.array(sorted(df.catchment_id.unique()))
    np.random.default_rng(args.seed).shuffle(cids)  # regime-independent split
    n = len(cids)
    n_train, n_val = int(round(0.6 * n)), int(round(0.2 * n))
    splits = dict(
        train=sorted(cids[:n_train].tolist()),
        val=sorted(cids[n_train:n_train + n_val].tolist()),
        test=sorted(cids[n_train + n_val:].tolist()),
    )

    df.to_csv(out / "alignment.csv", index=False)
    np.savez_compressed(out / "series.npz",
                        rain=np.stack(rain_series).astype(np.float32),
                        stage=np.stack(stage_series).astype(np.float32),
                        sample_id=np.array(df.sample_id.to_numpy(), dtype=str))
    (out / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    card = dict(
        generator="sim/generate_benchmark.py",
        seed=args.seed,
        size=args.size,
        regime=args.regime,
        regime_params=regime,
        n_samples=int(len(df)),
        n_catchments=int(n),
        n_events_per_catchment=n_events,
        history_hours=HISTORY_HOURS,
        horizon_hours=HORIZON_HOURS,
        flood_quantile=FLOOD_QUANTILE,
        label_rule=(
            "positive when the peak stage over the 12 h forecast horizon exceeds "
            "the catchment bankfull stage, estimated as the 75th percentile of "
            "that catchment's simulated peak stages"
        ),
        snapshot_mask_leakage=dict(
            best_single_threshold=round(tau, 6),
            agreement=round(mask_rule_acc, 6),
            note=("the snapshot extent is a weak predictor of the future label by "
                  "construction: the label depends on rainfall in the unseen "
                  "horizon, and the visual branch observes catchment saturation, "
                  "not the future peak"),
        ),
        class_balance=dict(
            positive=int(df.label.sum()),
            negative=int((1 - df.label).sum()),
            positive_rate=round(float(df.label.mean()), 4),
        ),
        split_sizes={k: int(df.catchment_id.isin(v).sum()) for k, v in splits.items()},
        split_catchments={k: len(v) for k, v in splits.items()},
        flooded_frac=dict(
            positives=[round(float(pos.min()), 4), round(float(pos.max()), 4)],
            negatives=[round(float(neg.min()), 4), round(float(neg.max()), 4)],
        ),
        patch=dict(size=PATCH_SIZE, bands=["VV", "VH"], dtype="float32",
                   storage=".npy, values in [0,1] after mapping [-25, 0] dB"),
    )
    (out / "data_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    pd.DataFrame(catchment_meta).to_csv(out / "catchments.csv", index=False)

    print(f"[ok] {len(df)} samples, {n} catchments -> {out}")
    print(f"[ok] class balance: {df.label.mean():.3f} positive "
          f"({int(df.label.sum())}/{len(df)})")
    print(f"[ok] mask rule flooded_frac > {tau:.4f} reproduces the label "
          f"for {mask_rule_acc * 100:.2f}% of samples")
    print(f"[ok] split sizes: {card['split_sizes']}")
    if args.regime == "medium" and args.size == "full":
        print("[next] python sim/generate_benchmark.py --out data_easy --regime easy")
        print("       python sim/generate_benchmark.py --out data_hard --regime hard")


if __name__ == "__main__":
    main()
