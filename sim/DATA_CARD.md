# Data card — procedural trimodal flood benchmark (v2)

**Status: synthetic. This is not observed data and must never be described as such.**

Version 2 of this project replaces the submitted dataset with a documented,
seeded, reproducible benchmark. This card records exactly what the benchmark
is, why it exists, how it was generated, what it can and cannot support, and
which diagnostics were run on it.

The authoritative machine-readable record is `data/data_card.json`, written by
the generator on every run; this document explains it. The learnability audit
is `data/audit.json`, written by `sim/audit_benchmark.py`.

---

## 1. Why the dataset was replaced

The submitted repository (`dataset/flood_dataset.csv`) contained one tabular
table, not a multimodal corpus:

| Finding | Evidence |
|---|---|
| 288 rows, not 424 | `wc -l dataset/flood_dataset.csv`; 121 flood / 167 dry (42% positive) |
| "Rainfall modality" is a copy of the gauge history | `dataset/tsmixer_input.csv` is numerically identical to the `h0..h9` columns |
| The label is a threshold on a feature | `label = (water_level > 5.0)`, and `average == mean(h0..h9)` |
| The task is linearly solvable | 5-fold cross-validated logistic regression on the 10 gauge numbers: **AUROC 0.997, F1 0.971** |
| No imagery is present | no `.npy`/`.tif` patches in the repository; `.gitignore` excludes `*.npy`, `*.pth`, `*.pt` |

A linear probe on ten numbers outperforming the reported network means the old
dataset cannot distinguish a multimodal model from a threshold rule. No
conclusion drawn from it is about fusion, federation, or heterogeneity.

## 2. What the benchmark is

One sample is **one forecast issue for one catchment**:

| Field | Shape / type | Meaning |
|---|---|---|
| `rain` | 24 × 1 float32, mm/h | hourly rainfall, observed with log-normal multiplicative noise |
| `stage` | 24 × 1 float32, m | hourly river stage, 1 cm quantisation, additive Gaussian noise |
| `patch` | 64 × 64 × 2 float32 | dual-polarisation SAR-like snapshot (VV, VH) in dB mapped to [0, 1] |
| `label` | {0, 1} | 1 if the peak stage in the next 12 h exceeds the catchment bankfull stage |
| `horizon_peak_stage` | float, m | the regression target for NSE |

The catchment's bankfull stage is the 75th percentile of its own simulated peak
stages, which yields a 26% positive rate. Because the threshold is
per-catchment, a model cannot solve the task by learning one global stage
cut-off.

### Generation

`sim/generate_benchmark.py`, seed 2026:

1. 60 catchments, each with area, storage constant, impervious fraction,
   baseflow, rating curve, and a terrain patch with a meandering channel and an
   optional urban block.
2. 50 storm events per catchment. Storms are placed to **straddle the snapshot
   hour**, so the forecast horizon contains their recession limb. This is a
   nowcast-plus-short-lead problem, not a 12 h-ahead storm forecast.
3. A linear reservoir convolves effective rainfall into discharge; a power-law
   rating curve maps discharge to stage. Units are metres throughout; there is
   no per-event rescaling (that would erase the signal).
4. Two latent variables drive the visual modality and are **not observed by the
   gauge**: catchment saturation (soil and wetland state) and, separately,
   unobserved drainage capacity. Saturation raises the runoff coefficient;
   drainage lowers it. Both are sampled per event.
5. The SAR patch renders inundation from snapshot stage plus saturation: a
   base channel, saturation-driven wetland/pond extent, and pluvial pooling in
   the urban block, then VV/VH backscatter with multiplicative speckle.

### Regimes

| Regime | Rain noise σ | Stage noise σ | Speckle looks | Urban clutter | Directory |
|---|---|---|---|---|---|
| easy | 0.25 | 0.05 m | 4 | none | `data_easy` |
| medium | 0.50 | 0.12 m | 1 | 0.5 | `data` |
| hard | 0.90 | 0.25 m | 1 | 1.0 | `data_hard` |

All three share one catchment split, so differences between regimes are noise
and not a changed partition.

## 3. Splits

Catchment-grouped, written to `splits.json`:

| Split | Catchments | Samples |
|---|---|---|
| train | 36 | 1800 |
| val | 12 | 600 |
| test | 12 | 600 |

No catchment contributes to more than one split. This matters more than it
looks: several of the model's inputs are catchment-specific (terrain, rating
curve), so a random per-sample split would leak catchment identity and inflate
every score. Standardisation statistics are fitted on the training split only
and frozen.

## 4. Leakage and learnability diagnostics

### The snapshot mask does not reveal the label

A rule "flooded fraction > τ", with τ chosen at the best point on the whole
set, reproduces the label for **74.0%** of samples (`data_card.json →
snapshot_mask_leakage`). The snapshot is informative but not decisive, which is
what a forecast problem should look like: the label depends on rain that has
not fallen yet.

### The task is non-trivial and fusion is non-redundant

Weak probes (logistic regression + shallow gradient boosting, 5-fold
cross-validation grouped by catchment) on summary features:

| Input | AUROC | AUPRC |
|---|---|---|
| rain only | 0.863 | 0.732 |
| stage only | 0.872 | 0.761 |
| patch only | 0.754 | 0.466 |
| flooded fraction only | 0.706 | 0.401 |
| rain + stage | 0.884 | 0.791 |
| rain + stage + patch | **0.894** | **0.803** |

These are lower bounds from deliberately weak probes, not the performance of
`TriModalFloodNet`. The properties that matter for the paper:

* no single modality is sufficient (best single-modality AUROC 0.872);
* the task is not linearly separable to 1.0 (contrast the 0.997 of the old
  table);
* adding the visual modality to the two time series helps (+0.022 AUROC), so
  image fusion is not decorative.

Running the audit is mandatory before publication:

```
python sim/audit_benchmark.py --data data
```

## 5. Intended use

Supported:

* comparing federated aggregation schemes under label and modality skew;
* comparing width-slicing policies at a fixed data partition;
* measuring robustness to missing modalities and calibration quality;
* exact reproduction, because generation is seeded and split assignment does
  not depend on the regime.

Not supported:

* any claim about real flood forecasting skill;
* transfer to a specific basin without recalibration;
* statements about real SAR statistics — the patch model reproduces the
  qualitative VV/VH contrast between water and land, not the distribution of
  Sentinel-1 scenes;
* comparison against published accuracies on real datasets.

The parameter values are modelling assumptions chosen to be hydrologically
plausible, not fitted to observations. Section 6 of the manuscript states this.

## 6. Reproduction

```
python sim/generate_benchmark.py --out data       --size full --regime medium
python sim/generate_benchmark.py --out data_easy  --size full --regime easy
python sim/generate_benchmark.py --out data_hard  --size full --regime hard
python sim/audit_benchmark.py   --data data
```

Generation is deterministic given `--seed`; the full benchmark takes about 22 s
on one CPU core and produces 3000 patches (31 MB) plus `alignment.csv`,
`series.npz`, `splits.json`, `catchments.csv`, and `data_card.json`.

The metric half of the audit (`audit_benchmark.py`) is deterministic up to
floating-point summation order; it is not bit-identical across BLAS builds, so
quote the committed `audit.json` rather than re-deriving the number.

## 7. Files

| File | Contents |
|---|---|
| `alignment.csv` | one row per sample: id, catchment, patch path, flooded fraction, snapshot stage, horizon peak, bankfull stage, label, latent drivers |
| `series.npz` | `rain[n,24]`, `stage[n,24]`, `sample_id[n]` |
| `patches/<id>.npy` | 64 × 64 × 2 float32 |
| `splits.json` | catchment ids per split |
| `catchments.csv` | catchment parameters |
| `data_card.json` | the record above, machine-readable |
| `audit.json` | probe results |

## 8. Versioning

Generator version is the git commit that produced a run; every experiment
directory stores the full `Config`, including `data_dir` and `regime`, so a
result can be traced to the bytes it was trained on. If the generator changes,
regenerate all three regimes and re-run the audit; do not mix directories
generated by different commits.
