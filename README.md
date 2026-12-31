# TriModalFloodNet (v3)

**Modality-aware heterogeneous federated learning for trimodal flood nowcasting** across dual-polarisation SAR imagery, hourly rainfall time series, and river gauge stage observations.

> **Benchmark & Scope Notice:** All experiments run on a reproducible **synthetic** catchment-grouped benchmark (`3,000` samples across `60` catchments; `1,800` train / `600` val / `600` test) across three noise regimes (`easy`, `medium`, `hard`), not observed real-world flood records. See [sim/DATA_CARD.md](sim/DATA_CARD.md) for data generation and audit details.

---

## Architecture & Federated Training Pipeline

```mermaid
flowchart LR
    subgraph Inputs["Trimodal Inputs (per client tier)"]
        I["SAR Patch (64x64x2)"] --> CNN["Frozen ResNet-18 + CBAM"]
        R["Rainfall (24x1)"] --> TSM["Width-Sliced TSMixer (rate 1.0 / 0.5)"]
        G["Gauge + Rainfall (24x1)"] --> NARX["Width-Sliced NARX MLP (rate 1.0 / 0.5)"]
    end

    CNN --> MD["Subset Modality Dropout (p=0.5) + 3-Bit Presence Gate"]
    TSM --> MD
    NARX --> MD

    MD --> FUS["Modality-Aligned Slot Fusion (LayerNorm)"]
    FUS --> CLS["Flood Classifier Head (FedLC + Consistency Loss)"]
    FUS --> REG["Stage Regression Head (NSE)"]

    CLS --> SRV["Server Aggregation (HeteroFL / FedAvgM b=0.7, stage_momentum=0.0)"]
    REG --> SRV
    SRV --> CAL["Validation Platt Scaling (Cal ECE) & Subset Evaluation"]
```

### Default Client Deployment (`20` clients, Dirichlet `α = 0.2`)

```mermaid
flowchart TD
    S["Global Server Model (rate=1.0, 100,721 trainable params)"] --> T1["Tier 1: 6 Gateways (rate=1.0, SAR + Rain + Gauge)"]
    S --> T2["Tier 2: 8 Gauge Stations (rate=0.5, Rain + Gauge)"]
    S --> T3["Tier 3: 6 Rain Nodes (rate=0.5, Rain only)"]
    T1 --> AGG["Weighted Parameter + Filtered Encoder BN Calibration (n >= 16)"]
    T2 --> AGG
    T3 --> AGG
```

### What `v3` Implements
- **Modality-aligned slot slicing (`heterofl/heterofl_ops.py`):** Slices `fc1` / `fusion_norm` by modality slot rather than naive prefix truncation, preserving rain and gauge feature channels for `rate = 0.5` clients.
- **Filtered encoder BN calibration:** Updates BatchNorm running statistics only from clients holding `>= 16` samples (`bn_min_samples=16`), keeping fusion normalization static (`LayerNorm`).
- **FedLC (`fedlc_tau=0.5`) & Modality-Consistent Dropout (`consistency_weight=0.15`):** Debiases skewed client label priors under non-IID Dirichlet splits and distills full-modality predictions onto dropped-modality views (`heterofl/training.py`).
- **Regression-head momentum decoupling (`stage_momentum=0.0`):** Keeps `FedAvgM` (`server_momentum=0.7`) on shared/classification weights while resetting momentum on `stage_head.*` to stabilize NSE regression.
- **Post-hoc calibration & extended baselines:** Validation-fitted Platt/affine scaling (`Cal ECE`), MC-dropout diagnostics, plus **FedRolex** (`fedrolex`) and unimodal FL (`fl_img`, `fl_rain`, `fl_gauge`) baselines across `144` completed runs (`78` core/regime + `66` sweeps).

---

## Main Benchmark Results (`medium` regime, `α = 0.2`, 20 clients, 5 seeds)

| Setting | F1 (± SD) | AUROC (± SD) | CSI | Raw ECE | Cal ECE | NSE | Upload / run |
|---|---:|---:|---:|---:|---:|---:|---:|
| `centralized` *(pooled upper bound)* | `0.724 ± 0.012` | `0.894 ± 0.005` | `0.567` | `0.203` | `0.035` | `0.582` | `0.0 MB` |
| `fedavg_full` *(oracle: all 3 sensors)* | `0.669 ± 0.037` | `0.836 ± 0.023` | `0.503` | `0.217` | `0.042` | `0.383` | `404.2 MB` |
| **`heterofl_moddrop` (ours)** | **`0.663 ± 0.033`** | **`0.837 ± 0.030`** | **`0.496`** | `0.313` | **`0.043`** | **`0.182`** | **`149.4 MB`** |
| `fedprox` | `0.662 ± 0.021` | `0.848 ± 0.031` | `0.495` | `0.212` | `0.042` | `-0.290` | `149.4 MB` |
| `fl_gauge` *(unimodal baseline)* | `0.662 ± 0.062` | `0.804 ± 0.060` | `0.497` | `0.286` | `0.070` | `0.278` | `45.3 MB` |
| `heterofl` | `0.658 ± 0.036` | `0.832 ± 0.031` | `0.492` | `0.245` | `0.048` | `-0.872` | `149.4 MB` |
| `fjord` | `0.656 ± 0.047` | `0.840 ± 0.040` | `0.490` | `0.225` | `0.049` | `0.280` | `129.7 MB` |
| `fedrolex` | `0.635 ± 0.027` | `0.815 ± 0.033` | `0.465` | `0.225` | `0.046` | `0.195` | `149.4 MB` |
| `fl_rain` *(unimodal baseline)* | `0.628 ± 0.019` | `0.815 ± 0.026` | `0.458` | `0.218` | `0.050` | `-0.016` | `46.7 MB` |
| `fedavg_half` *(oracle: all 3 sensors)* | `0.607 ± 0.091` | `0.798 ± 0.063` | `0.440` | `0.206` | `0.050` | `0.092` | `245.0 MB` |
| `fl_img` *(unimodal baseline)* | `0.503 ± 0.027` | `0.708 ± 0.033` | `0.336` | `0.227` | `0.049` | `-0.016` | `94.7 MB` |
| `local_only` | `0.336 ± 0.087` | `0.640 ± 0.051` | `0.224` | `0.390` | — | — | `0.0 MB` |

### Key Quantitative Takeaways
- **Top realistic heterogeneous FL baseline:** `heterofl_moddrop` beats `FedRolex` on **5 / 5 seeds** (`+0.0281` F1, 95% seed CI `[0.0127, 0.0494]`, catchment-clustered `p = 0.0032`), and outperforms `fedavg_half`, `fl_rain`, `fl_img`, and `local_only` (`p = 0.0000`).
- **Matches the full-sensor oracle at 63% lower upload:** Statistically indistinguishable from `fedavg_full` (`0.663` vs `0.669`, `ΔF1 = -0.0059`, `p = 0.8512`) while cutting upload from `404.2 MB` to `149.4 MB` (`63.0%` reduction) and supporting `rate = 0.5` edge nodes.
- **More stable & fault-tolerant than `fl_gauge`:** Cuts F1 seed standard deviation nearly in half (`0.033` vs `0.062`), improves AUROC (`0.837` vs `0.804`), and maintains **`0.801` AUROC on `img+rain`** when gauges fail (whereas `fl_gauge` drops to `0.469`).

---

## Visual Summary & Paper Figures

### 1. Method Comparison & Learning Curves (`medium`)

| Setting Comparison | Training Convergence |
|---|---|
| ![Setting Comparison](paper_figures/fig_setting_comparison_medium.png) | ![Learning Curves](paper_figures/fig_learning_curves_medium.png) |

### 2. Missing-Modality & Dropout Robustness

| Missing-Modality Subset Performance | Modality Dropout Rate & Masking Sweep |
|---|---|
| ![Missing Modality Matrix](paper_figures/fig_missing_modality_medium.png) | ![Dropout Sweep](paper_figures/fig_dropout_sweep_medium.png) |

**Missing-modality summary (`v3` 5-seed mean, `F1 / AUROC`):**

| Subset | `heterofl_moddrop` | `heterofl` | `fedavg_full` *(oracle)* | `fedrolex` |
|---|---:|---:|---:|---:|
| `gauge` (1 mod) | **`0.563 / 0.752`** | `0.511 / 0.629` | `0.549 / 0.563` | `0.529 / 0.688` |
| `img` (1 mod) | `0.475 / 0.627` | `0.451 / 0.622` | **`0.498 / 0.709`** | `0.449 / 0.616` |
| `rain` (1 mod) | `0.606 / 0.789` | `0.610 / 0.784` | `0.545 / 0.654` | `0.588 / 0.774` |
| `img+gauge` (2 mod) | `0.529 / 0.754` | `0.494 / 0.662` | **`0.587 / 0.783`** | `0.502 / 0.683` |
| `img+rain` (2 mod) | `0.603 / 0.801` | `0.604 / 0.808` | **`0.632 / 0.806`** | `0.586 / 0.783` |
| `rain+gauge` (2 mod) | `0.653 / 0.821` | **`0.657 / 0.828`** | `0.582 / 0.691` | `0.613 / 0.824` |
| `img+rain+gauge` (3 mod) | `0.663 / 0.837` | `0.658 / 0.832` | **`0.669 / 0.836`** | `0.635 / 0.815` |

### 3. Noise Regime Robustness (`easy`, `medium`, `hard`)

![Noise Regime Robustness](paper_figures/fig_regime_robustness.png)

| Regime | `fedavg_full` *(oracle)* F1 / AUROC | `heterofl_moddrop` F1 / AUROC | `fedavg_half` *(oracle)* F1 / AUROC | `heterofl_moddrop` Cal ECE |
|---|---:|---:|---:|---:|
| `easy` (3 seeds) | `0.699 ± 0.022 / 0.863` | `0.686 ± 0.017 / 0.861` | `0.696 ± 0.064 / 0.857` | `0.042` |
| `medium` (5 seeds) | `0.669 ± 0.037 / 0.836` | `0.663 ± 0.033 / 0.837` | `0.607 ± 0.091 / 0.798` | `0.043` |
| `hard` (3 seeds) | `0.663 ± 0.025 / 0.836` | **`0.645 ± 0.023 / 0.833`** | `0.625 ± 0.030 / 0.803` | **`0.038`** |

### 4. Calibration, Communication & Efficiency

| Platt Calibration (`medium`) | Upload Budget vs. F1 (`medium`) | Compute & Parameter Efficiency |
|---|---|---|
| ![Calibration](paper_figures/fig_calibration_medium.png) | ![Communication](paper_figures/fig_communication_medium.png) | ![Efficiency](paper_figures/fig_efficiency.png) |

---

## Ablation & Sweep Summary (`runs_sweeps/`, 3 seeds each)

From [results/sweeps_summary.md](results/sweeps_summary.md):
- **Component ablations (vs. `drop_0.50`: `0.656 F1`, `0.838 AUROC`, `0.092 NSE`):**
  - `abl_no_cons` (`consistency_weight=0.0`): `0.645 F1`, `0.827 AUROC`, `-0.100 NSE`
  - `abl_no_fedlc` (`fedlc_tau=0.0`): `0.653 F1`, `0.817 AUROC`
  - `abl_no_cbam`: `0.624 F1`; `abl_batchnorm`: `0.638 F1`; `abl_aggregate_bn`: `0.574 F1`; `abl_ce`: `0.629 F1`; `abl_wce`: `0.646 F1`
- **Masking scheme:** Subset masking (`0.656 F1`, `0.838 AUROC`, `rain` AUROC `0.775`) beats independent masking (`0.617 F1`, `0.807 AUROC`, `rain` AUROC `0.600`).
- **Heterogeneity sweep (`α`):** `α=0.1` (`0.592 F1 / 0.790 AUROC`) → `α=0.2` (`0.656 / 0.838`) → `α=0.3` (`0.684 / 0.854`) → `α=1.0` (`0.708 / 0.878, NSE 0.475`) → `IID` (`0.686 / 0.862, NSE 0.571`).
- **Partial participation:** `part_0.5` reaches **`0.672 ± 0.016 F1`** (`AUROC 0.843`) at **`73.6 MB`** upload (**82% upload savings vs. `fedavg_full`**); `part_0.3` reaches `0.666 F1` at `44.9 MB` (**89% savings**).
- **Client scaling (`α = 0.2`):** `clients_10` (`0.641 ± 0.071 F1`, `74.8 MB`), `clients_20` (`0.656 ± 0.029 F1`, `149.4 MB`), `clients_40` (`0.623 ± 0.063 F1`, `298.6 MB`).

---

## Honest Scope & Limitations

- **Synthetic benchmark:** `data/`, `data_easy/`, and `data_hard/` are generated procedurally (`sim/generate_benchmark.py`); results demonstrate controlled-noise federated learning behavior rather than operational real-world hydrology forecasting.
- **Oracle baselines:** `fedavg_full` and `fedavg_half` assume all clients hold all three modalities and serve as upper-bound references.
- **MC-dropout uncertainty negative result:** Validation Platt scaling calibrates probabilities cleanly (`Cal ECE = 0.038–0.043`), but head-only MC-dropout variance does not increase monotonically as modalities drop (`3mod: 0.0033`, `2mod: 0.0027`, `1mod: 0.0026`) or predict misclassifications (`uncertainty_error_auroc = 0.477`; see [fig_uncertainty_medium.png](paper_figures/fig_uncertainty_medium.png)).
- **Hardware & privacy scope:** Measured batch latency (`0.03 ms/sample` at `bs=256`, `PyTorch 2.5.1+cu121`) was benchmarked on an `NVIDIA GeForce RTX 3050 Laptop GPU` (`100,721` trainable params at `rate=1.0`, `61,089` at `rate=0.5`), not edge microcontrollers, and no DP-SGD/privacy-attack experiments were run.

---

## Repository Layout & Quick Reproduction

```text
check_setup.py            Pre-flight environment, CUDA, data, and forward/backward check
requirements.txt          Python dependencies
sim/                      Benchmark generator, audit script, and DATA_CARD.md
models/                   CNN+CBAM, TSMixer, NARX, and TriModalFloodNet fusion model
heterofl/                 Config, data loader, HeteroFL/FedRolex ops, losses, metrics, training
experiments/              Staged runner (run_all.py), single-run driver, aggregation, tests, plots
runs/                     78 saved core + noise-regime runs
runs_sweeps/              66 saved ablation and sweep runs
results/                  Aggregated CSV/Markdown tables, paired_tests.csv, claims.json
paper_figures/            21 PNG figures generated from saved v3 runs
COMPARISON_v2_vs_v3.md    Side-by-side comparison across v1, v2, and v3
```

```bash
pip install -r requirements.txt

# 1. Regenerate the synthetic benchmark regimes (ignored by git)
python sim/generate_benchmark.py --out data      --size full  --regime medium
python sim/generate_benchmark.py --out data_easy --size full  --regime easy
python sim/generate_benchmark.py --out data_hard --size full  --regime hard
python sim/generate_benchmark.py --out data_smoke --size smoke
python sim/audit_benchmark.py    --data data

# 2. Verify environment & CUDA
python check_setup.py

# 3. Run all 144 experiments (resumable: skips completed metrics.json)
python -m experiments.run_all --stages core,regimes --seeds 0,1,2,3,4 --out-dir runs
python -m experiments.run_all --stages ablations,dropout,heterogeneity,participation,clients --seeds 0,1,2 --out-dir runs_sweeps

# 4. Regenerate tables, paired catchment-clustered tests, and figures
python -m experiments.aggregate_results --runs runs --out results
python -m experiments.paired_tests      --runs runs --out results
python -m experiments.make_figures      --runs runs --results results --out paper_figures
```
