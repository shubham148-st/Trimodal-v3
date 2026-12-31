# TriModalFloodNet Comparison: v1 → v2 → v3

All numbers below are compiled directly from saved run artifacts in `v2` (`results/` in the parent v2 archive) and [results/](results/) (`v3`).

---

## 1. Architectural & Algorithmic Progression

| Version | Key Changes | Status |
|---|---|---|
| **v1 (Submitted)** | Hard-coded constants (`94.2%` F1), duplicated gauge/rain table (288 rows), `modality_dropout` missing | Discarded (non-reproducible) |
| **v2 (Fixed & Re-run)** | Synthetic catchment-grouped benchmark (`3,000` samples, 60 catchments), `modality_dropout=0.5` actually enabled, modality-aligned slot slicing on `fc1`/`fusion_norm`, encoder BN calibration (`n >= 16`), `FedAvgM (β=0.7)` | Complete (58 core+regime + 60 sweep runs) |
| **v3 (Enhanced + C9/C16/C21)** | Adds **FedLC** client prior debiasing (`τ=0.5`), **Modality-Consistent Dropout** (`λ=0.15`), regression-head momentum decoupling (`stage_momentum=0.0`), Platt/affine calibration (`Cal ECE`), MC-dropout error & missing-sensor variance diagnostics, plus **FedRolex** & **Unimodal FL** (`fl_img`, `fl_rain`, `fl_gauge`) baselines | Complete (`78` core+regime + `66` sweep runs in `v3/`) |

---

## 2. Core 5-Seed Benchmark (`medium` regime, `α = 0.2`, 20 clients)

| Setting | v2 F1 (± SD) | v3 F1 (± SD) | v2 AUROC | v3 AUROC | v2 ECE | v3 Raw / Cal ECE | v2 NSE | v3 NSE | Upload / run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `centralized` | 0.713 ± 0.008 | **0.724 ± 0.012** | 0.893 | **0.894** | 0.197 | 0.203 / **0.035** | **0.590** | 0.582 | 0.0 MB |
| `fedavg_full` *(oracle)* | 0.650 ± 0.039 | **0.669 ± 0.037** | 0.822 | **0.836** | **0.204** | 0.217 / **0.042** | 0.294 | **0.383** | 404.2 MB |
| **`heterofl_moddrop`** | 0.654 ± 0.045 | **0.663 ± 0.033** | **0.840** | 0.837 | 0.419 | 0.313 / **0.043** | 0.115 | **0.182** | **149.4 MB** |
| `fedprox` | 0.648 ± 0.021 | **0.662 ± 0.021** | 0.824 | **0.848** | 0.307 | **0.212** / **0.042** | **0.256** | -0.290 | 149.4 MB |
| `fl_gauge` *(unimodal)* | — | **0.662 ± 0.062** | — | 0.804 | — | 0.286 / 0.070 | — | 0.278 | 45.3 MB |
| `heterofl` | 0.627 ± 0.043 | **0.658 ± 0.036** | 0.803 | **0.832** | 0.257 | **0.245** / **0.048** | -0.312 | -0.872 | 149.4 MB |
| `fjord` | 0.644 ± 0.059 | **0.656 ± 0.047** | 0.827 | **0.840** | 0.225 | 0.225 / **0.049** | **0.391** | 0.280 | 129.7 MB |
| `fedrolex` | — | 0.635 ± 0.027 | — | 0.815 | — | 0.225 / 0.046 | — | 0.195 | 149.4 MB |
| `fl_rain` *(unimodal)* | — | 0.628 ± 0.019 | — | 0.815 | — | 0.218 / 0.050 | — | -0.016 | 46.7 MB |
| `fedavg_half` *(oracle)* | 0.606 ± 0.099 | **0.607 ± 0.091** | 0.777 | **0.798** | 0.284 | **0.206** / **0.050** | **0.115** | 0.092 | 245.0 MB |
| `fl_img` *(unimodal)* | — | 0.503 ± 0.027 | — | 0.708 | — | 0.227 / 0.049 | — | -0.016 | 94.7 MB |
| `local_only` | 0.336 ± 0.087 | 0.336 ± 0.087 | 0.640 | 0.640 | 0.390 | 0.390 / — | — | — | 0.0 MB |

---

## 3. Noise Regime Robustness (`easy`, `medium`, `hard`, 3 seeds for `easy`/`hard`)

| Regime | Setting | v2 F1 (± SD) | v3 F1 (± SD) | v2 AUROC | v3 AUROC | v3 Cal ECE | v3 NSE |
|---|---|---:|---:|---:|---:|---:|---:|
| **easy** | `fedavg_full` *(oracle)* | 0.680 ± 0.058 | **0.699 ± 0.022** | **0.865** | 0.863 | 0.054 | **0.538** |
| **easy** | `fedavg_half` *(oracle)* | 0.678 ± 0.092 | **0.696 ± 0.064** | 0.835 | **0.857** | 0.052 | -0.024 |
| **easy** | **`heterofl_moddrop`** | **0.690 ± 0.031** | 0.686 ± **0.017** | 0.847 | **0.861** | **0.042** | 0.453 |
| **hard** | `fedavg_full` *(oracle)* | 0.628 ± 0.056 | **0.663 ± 0.025** | 0.827 | **0.836** | 0.070 | **0.394** |
| **hard** | **`heterofl_moddrop`** | 0.614 ± 0.049 | **0.645 ± 0.023** | 0.812 | **0.833** | **0.038** | 0.115 |
| **hard** | `fedavg_half` *(oracle)* | 0.606 ± 0.077 | **0.625 ± 0.030** | 0.810 | 0.803 | 0.053 | 0.089 |

Key v3 regime gain: under `hard` noise, `heterofl_moddrop` gained **+0.031 F1** (`0.614 → 0.645`), **+0.021 AUROC** (`0.812 → 0.833`), halved seed variance (`0.049 → 0.023`), and achieved the lowest calibrated ECE (**`0.038`**).

---

## 4. Missing-Modality Matrix (`v3` `subsets.csv`, 5-seed mean)

| Subset | `heterofl_moddrop` (v3) F1 / AUROC | `heterofl` (v3) F1 / AUROC | `fedavg_full` (v3 oracle) F1 / AUROC | `fedrolex` (v3) F1 / AUROC |
|---|---:|---:|---:|---:|
| `gauge` (1 mod) | **0.563 / 0.752** | 0.511 / 0.629 | 0.549 / 0.563 | 0.529 / 0.688 |
| `img` (1 mod) | **0.475 / 0.627** | 0.451 / 0.622 | **0.498 / 0.709** | 0.449 / 0.616 |
| `rain` (1 mod) | **0.606 / 0.789** | **0.610 / 0.784** | 0.545 / 0.654 | 0.588 / 0.774 |
| `img+gauge` (2 mod) | **0.529 / 0.754** | 0.494 / 0.662 | **0.587 / 0.783** | 0.502 / 0.683 |
| `img+rain` (2 mod) | **0.603 / 0.801** | **0.604 / 0.808** | **0.632 / 0.806** | 0.586 / 0.783 |
| `rain+gauge` (2 mod) | **0.653 / 0.821** | **0.657 / 0.828** | 0.582 / 0.691 | 0.613 / 0.824 |
| `img+rain+gauge` (3 mod) | **0.663 / 0.837** | 0.658 / 0.832 | **0.669 / 0.836** | 0.635 / 0.815 |

---

## 5. `v3` Ablation & Sweep Highlights ([results/sweeps_summary.md](results/sweeps_summary.md))

- **New v3 component ablations (3 seeds vs `drop_0.50`: `0.656 F1`, `0.838 AUROC`, `0.092 NSE`):**
  - `abl_no_cons` (`consistency_weight=0.0`): drops to `0.645 F1`, `0.827 AUROC`, `-0.100 NSE`.
  - `abl_no_fedlc` (`fedlc_tau=0.0`): drops to `0.653 F1`, `0.817 AUROC`.
  - `abl_no_cbam`: `0.624 F1` (`-0.032 F1`); `abl_batchnorm`: `0.638 F1`; `abl_aggregate_bn`: `0.574 F1`; `abl_ce`: `0.629 F1`; `abl_wce`: `0.646 F1`.
- **Masking scheme:** Subset masking (`0.656 F1`, `0.838 AUROC`) beats independent masking (`0.617 F1`, `0.807 AUROC`, `rain` AUROC `0.600` vs `0.775`).
- **Heterogeneity (`α`):** `α=0.1` (`0.592 F1 / 0.790 AUROC`, up from v2 `0.571 / 0.761`) → `α=0.3` (`0.684 / 0.854`) → `α=1.0` (`0.708 / 0.878, NSE 0.475`) → `IID` (`0.686 / 0.862, NSE 0.571`).
- **Partial participation:** `part_0.5` achieves **`0.672 ± 0.016 F1 / 0.843 ± 0.026 AUROC`** at **`73.6 MB`** upload (**82% upload reduction vs `fedavg_full`**); `part_0.3` achieves `0.666 F1` at **`44.9 MB`** (**89% reduction**).
- **Client count (`clients`):** `10` clients (`0.641 ± 0.071 F1`, `0.830 AUROC`, `3` seeds), `20` clients (`0.656 ± 0.029 F1`, `0.838 AUROC`, `3` seeds), `40` clients (`0.623 ± 0.063 F1`, `0.804 AUROC`, `Cal ECE 0.045`, `3` seeds; fragmentation across 40 non-IID clients increases cross-seed variance).
