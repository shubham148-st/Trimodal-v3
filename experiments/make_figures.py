"""
Draw every figure in the manuscript from saved run artifacts.

There are no literals in this file except styling. If a figure's inputs are
missing, the script prints which run would produce them and skips the figure;
it never draws a placeholder curve. The fabricated charts in the submitted
repository (`codes/plots.py`, `results/chart*.png`) came from exactly that
mistake.

    python -m experiments.aggregate_results --runs runs --out results
    python -m experiments.make_figures --runs runs --results results --out paper_figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORDER = ["centralized", "local_only", "fl_img", "fl_rain", "fl_gauge",
         "fedavg_full", "fedavg_half", "fedprox", "heterofl",
         "heterofl_moddrop", "fjord", "fedrolex"]
COLOUR = {
    "centralized": "#1b1b1b", "local_only": "#8c8c8c",
    "fl_img": "#a6bddb", "fl_rain": "#74a9cf", "fl_gauge": "#3690c0",
    "fedavg_full": "#3b6ea5", "fedavg_half": "#77a1c9",
    "fedprox": "#2f8f6b", "heterofl": "#c46a1b",
    "heterofl_moddrop": "#b3352c", "fjord": "#7b4fa0", "fedrolex": "#d95f02",
}
LABEL = {
    "centralized": "Centralised", "local_only": "Local only",
    "fl_img": "Unimodal FL (SAR)", "fl_rain": "Unimodal FL (Rain)", "fl_gauge": "Unimodal FL (Gauge)",
    "fedavg_full": "FedAvg (full)", "fedavg_half": "FedAvg (half)",
    "fedprox": "FedProx", "heterofl": "HeteroFL",
    "heterofl_moddrop": "HeteroFL + moddrop (v3)", "fjord": "FjORD-style",
    "fedrolex": "FedRolex",
}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.autolayout": True,
})


def _order(values):
    known = [v for v in ORDER if v in set(values)]
    return known + sorted(set(values) - set(known))


def _save(fig, out: Path, name: str) -> None:
    path = out / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {path}")


# --------------------------------------------------------------------------
def fig_learning_curves(rounds: pd.DataFrame, out: Path) -> None:
    if rounds.empty or "f1_mean" not in rounds:
        print("[skip] learning curves: no results/rounds.csv")
        return
    for regime, block in rounds.groupby("regime"):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
        for metric, ax, label in (("f1", axes[0], "Validation F1"),
                                  ("auroc", axes[1], "Validation AUROC")):
            for setting in _order(block.setting.unique()):
                d = block[block.setting == setting].sort_values("round")
                if d.empty:
                    continue
                m, s = d[f"{metric}_mean"], d.get(f"{metric}_std")
                ax.plot(d["round"], m, color=COLOUR.get(setting, None),
                        lw=1.5, label=LABEL.get(setting, setting))
                if s is not None:
                    ax.fill_between(d["round"], m - s, m + s,
                                    color=COLOUR.get(setting, None), alpha=0.15,
                                    linewidth=0)
            ax.set_xlabel("Round")
            ax.set_ylabel(label)
            ax.set_ylim(0.0, 1.0)
        axes[1].legend(loc="lower right", fontsize=7)
        fig.suptitle(f"Learning curves — {regime} regime", fontsize=10)
        _save(fig, out, f"fig_learning_curves_{regime}.png")


def fig_setting_comparison(runs: pd.DataFrame, out: Path) -> None:
    if runs.empty:
        print("[skip] setting comparison: no runs")
        return
    for regime, block in runs.groupby("regime"):
        settings = _order(block.setting.unique())
        g = block.groupby("setting")
        fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
        for ax, metric, title in zip(axes, ("f1", "auroc", "csi"),
                                     ("F1", "AUROC", "CSI")):
            means = [g[metric].mean().get(s, np.nan) for s in settings]
            sds = [g[metric].std().get(s, 0.0) for s in settings]
            x = np.arange(len(settings))
            ax.bar(x, means, yerr=np.nan_to_num(sds), capsize=2.5,
                   color=[COLOUR.get(s, "#888") for s in settings], width=0.72)
            ax.set_xticks(x)
            ax.set_xticklabels([s.replace("_", "\n") for s in settings],
                               rotation=90, fontsize=6)
            ax.set_title(title, fontsize=9)
            ax.set_ylim(0, 1)
        axes[0].set_ylabel("Test score")
        fig.suptitle(f"Method comparison — {regime} regime", fontsize=10)
        _save(fig, out, f"fig_setting_comparison_{regime}.png")


def fig_regimes(summary: pd.DataFrame, out: Path) -> None:
    if summary.empty or summary.regime.nunique() < 2:
        print("[skip] regime comparison: fewer than two regimes present")
        return
    piv = summary.pivot_table(index="setting", columns="regime", values="f1_mean")
    piv = piv.reindex(_order(piv.index))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(piv))
    width = 0.8 / max(piv.shape[1], 1)
    for i, regime in enumerate(piv.columns):
        ax.bar(x + i * width, piv[regime], width=width, label=regime)
    ax.set_xticks(x + width * (piv.shape[1] - 1) / 2)
    ax.set_xticklabels([s.replace("_", "\n") for s in piv.index],
                       rotation=90, fontsize=6.5)
    ax.set_ylabel("Test F1")
    ax.legend(fontsize=7)
    _save(fig, out, "fig_regime_robustness.png")


def fig_missing_modality(subsets: pd.DataFrame, out: Path) -> None:
    if subsets.empty:
        print("[skip] missing-modality matrix: no subsets.csv")
        return
    for regime, block in subsets.groupby("regime"):
        best = block.groupby("setting")["f1_mean"].mean().idxmax()
        order = ["img", "rain", "gauge", "img+rain", "img+gauge",
                 "rain+gauge", "img+rain+gauge"]
        d = block[block.setting == best].copy()
        d["order"] = d["subset"].map({s: i for i, s in enumerate(order)})
        d = d.sort_values("order")
        fig, ax = plt.subplots(figsize=(6.2, 2.9))
        x = np.arange(len(d))
        width = 0.38
        ax.bar(x - width / 2, d["f1_mean"], width=width,
               yerr=d["f1_std"].fillna(0), capsize=2.5,
               color=COLOUR.get(best, "#555"),
               label="threshold re-selected on validation")
        if "f1_frozen_mean" in d:
            ax.bar(x + width / 2, d["f1_frozen_mean"], width=width,
                   color="#b9b9b9",
                   label="one threshold, frozen from the full-modality model")
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("+", "+\n") for s in d.subset], fontsize=7)
        ax.set_ylabel("Test F1")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=6.5, loc="upper left")
        ax.set_title(f"Missing-modality robustness — {LABEL.get(best, best)}, {regime}",
                     fontsize=9)
        _save(fig, out, f"fig_missing_modality_{regime}.png")


def _pool_sample_files(root: Path, filename: str) -> pd.DataFrame:
    frames = []
    for p in sorted(root.glob(f"*/{filename}")):
        cfg_path = p.parent / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        df = pd.read_csv(p)
        df["setting"] = cfg.get("setting")
        df["regime"] = cfg.get("regime")
        df["seed"] = cfg.get("seed")
        df["run"] = p.parent.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fig_calibration(root: Path, runs: pd.DataFrame, out: Path) -> None:
    preds = _pool_sample_files(root, "predictions.csv")
    if preds.empty:
        print("[skip] calibration: no predictions.csv")
        return
    for regime, block in preds.groupby("regime"):
        best = runs[runs.regime == regime].groupby("setting")["f1"].mean().idxmax()
        d = block[block.setting == best]
        edges = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(d["prob"], edges) - 1, 0, 9)
        xs, ys, ns = [], [], []
        for b in range(10):
            m = idx == b
            if m.sum() == 0:
                continue
            xs.append(d.loc[m, "prob"].mean())
            ys.append(d.loc[m, "label"].mean())
            ns.append(int(m.sum()))

        fig, ax = plt.subplots(figsize=(3.4, 3.2))
        ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#999", label="Perfect")
        ax.plot(xs, ys, marker="o", ms=3.5, lw=1.3,
                color=COLOUR.get(best, "#333"), label=LABEL.get(best, best))
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7, loc="upper left")
        ax.set_title(f"Calibration — {regime}", fontsize=9)
        _save(fig, out, f"fig_calibration_{regime}.png")


def fig_uncertainty(root: Path, runs: pd.DataFrame, out: Path) -> None:
    unc = _pool_sample_files(root, "uncertainty.csv")
    if unc.empty:
        print("[skip] uncertainty: no uncertainty.csv")
        return
    for regime, block in unc.groupby("regime"):
        best = runs[runs.regime == regime].groupby("setting")["f1"].mean().idxmax()
        d = block[block.setting == best].copy()
        if d["var"].nunique() < 5:
            print(f"[skip] uncertainty ({regime}): variance is degenerate")
            continue
        d["wrong"] = ((d["prob"] >= 0.5).astype(int) != d["label"].astype(int))
        d["bin"] = pd.qcut(d["var"], 5, labels=False, duplicates="drop")
        g = d.groupby("bin")
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
        axes[0].bar(g["wrong"].mean().index, g["wrong"].mean().values,
                    color=COLOUR.get(best, "#555"), width=0.72)
        axes[0].set_xlabel("Predictive-variance quintile")
        axes[0].set_ylabel("Error rate")
        axes[0].set_title("Errors concentrate in high-variance samples", fontsize=9)
        axes[1].hist([d.loc[~d.wrong, "var"], d.loc[d.wrong, "var"]],
                     bins=25, stacked=True, label=["correct", "wrong"],
                     color=["#9fb8cf", "#b3352c"])
        axes[1].set_xlabel("MC-dropout variance")
        axes[1].set_ylabel("Samples")
        axes[1].legend(fontsize=7)
        fig.suptitle(f"MC-dropout uncertainty — {regime}", fontsize=10)
        _save(fig, out, f"fig_uncertainty_{regime}.png")


def fig_efficiency(runs: pd.DataFrame, out: Path) -> None:
    d = runs.dropna(subset=["n_params_trainable", "latency_ms_per_sample"])
    if d.empty:
        print("[skip] efficiency: need n_params_trainable and latency")
        return
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    for setting in _order(d.setting.unique()):
        b = d[d.setting == setting]
        ax.scatter(b["n_params_trainable"] / 1e3, b["latency_ms_per_sample"],
                   s=22, alpha=0.85, color=COLOUR.get(setting, "#777"),
                   label=LABEL.get(setting, setting))
    ax.set_xlabel("Trainable parameters (thousands)")
    ax.set_ylabel("Latency (ms/sample)")
    ax.legend(fontsize=6.5)
    _save(fig, out, "fig_efficiency.png")


def fig_bytes(runs: pd.DataFrame, out: Path) -> None:
    d = runs.dropna(subset=["total_bytes_uploaded"])
    if d.empty or d["total_bytes_uploaded"].max() == 0:
        print("[skip] communication: no uploaded bytes recorded")
        return
    for regime, block in d.groupby("regime"):
        g = block.groupby("setting")["total_bytes_uploaded"].agg(["mean", "std"])
        g = g.reindex(_order(g.index))
        fig, ax = plt.subplots(figsize=(4.6, 2.9))
        ax.bar(np.arange(len(g)), g["mean"] / 1e6,
               yerr=(g["std"] / 1e6).fillna(0), capsize=2.5,
               color=[COLOUR.get(s, "#888") for s in g.index], width=0.72)
        ax.set_xticks(np.arange(len(g)))
        ax.set_xticklabels([s.replace("_", "\n") for s in g.index],
                           rotation=90, fontsize=6.5)
        ax.set_ylabel("Uploaded per run (MB)")
        ax.set_title(f"Communication cost — {regime}", fontsize=9)
        _save(fig, out, f"fig_communication_{regime}.png")


def fig_dropout_sweep(runs: pd.DataFrame, out: Path,
                      sweeps_runs: pd.DataFrame | None = None) -> None:
    d = runs[runs.setting.str.contains("moddrop", na=False)]
    if (d.empty or d["modality_dropout"].nunique() < 2) and sweeps_runs is not None and not sweeps_runs.empty:
        d = sweeps_runs[
            sweeps_runs["run"].str.startswith("drop_", na=False)
            & ~sweeps_runs["run"].str.startswith("drop_indep_", na=False)
        ]
    if d.empty or d["modality_dropout"].nunique() < 2:
        print("[skip] dropout sweep: need runs at several dropout rates")
        return
    for regime, block in d.groupby("regime"):
        g = block.groupby("modality_dropout")["f1"].agg(["mean", "std"])
        fig, ax = plt.subplots(figsize=(3.6, 2.9))
        ax.errorbar(g.index, g["mean"], yerr=g["std"].fillna(0),
                    marker="o", ms=4, capsize=2.5, color=COLOUR["heterofl_moddrop"])
        ax.set_xlabel("Modality-dropout probability")
        ax.set_ylabel("Test F1")
        ax.set_title(f"Dropout sweep — {regime}", fontsize=9)
        _save(fig, out, f"fig_dropout_sweep_{regime}.png")


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", type=Path)
    ap.add_argument("--results", default="results", type=Path)
    ap.add_argument("--out", default="paper_figures", type=Path)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(args.results / "runs.csv") if (args.results / "runs.csv").exists() else pd.DataFrame()
    summary_path = args.results / "summary.csv"
    summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    rounds_path = args.results / "rounds.csv"
    rounds = pd.read_csv(rounds_path) if rounds_path.exists() else pd.DataFrame()
    subsets_path = args.results / "subsets.csv"
    subsets = pd.read_csv(subsets_path) if subsets_path.exists() else pd.DataFrame()
    sweeps_path = args.results / "sweeps_runs.csv"
    sweeps_runs = pd.read_csv(sweeps_path) if sweeps_path.exists() else pd.DataFrame()

    if runs.empty:
        raise SystemExit("run experiments.aggregate_results first")

    fig_learning_curves(rounds, args.out)
    fig_setting_comparison(runs, args.out)
    fig_regimes(summary, args.out)
    fig_missing_modality(subsets, args.out)
    fig_calibration(args.runs, runs, args.out)
    fig_uncertainty(args.runs, runs, args.out)
    fig_efficiency(runs, args.out)
    fig_bytes(runs, args.out)
    fig_dropout_sweep(runs, args.out, sweeps_runs=sweeps_runs)


if __name__ == "__main__":
    main()
