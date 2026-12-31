"""
Collect every finished run into one table.

Reads only what the runs wrote (`config.json`, `metrics.json`, `rounds.csv`,
`subsets.csv`, `clients.csv`, `predictions.csv`, `uncertainty.csv`). Nothing is
computed from memory or typed in by hand, so the tables in the paper and the
files on disk cannot disagree.

    python -m experiments.aggregate_results --runs runs --out results

Writes:
    results/runs.csv        one row per run, every scalar metric
    results/summary.csv     mean / sd / n per (regime, setting)
    results/summary.md      the same table, ready to paste into the manuscript
    results/rounds.csv      per-round curves, averaged over seeds
    results/subsets.csv     missing-modality matrix, averaged over seeds
    results/claims.json     the exact numbers the paper is allowed to cite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCALARS = [
    "accuracy", "precision", "recall", "f1", "far", "csi", "auroc", "auprc",
    "ece", "brier", "nll", "nse", "nse_median_catchment", "rmse",
    "ece_mc", "mean_var", "uncertainty_error_auroc",
    "mean_var_3mod", "mean_var_2mod", "mean_var_1mod",
    "temperature", "ece_temperature", "nll_temperature",
    "ece_calibrated", "brier_calibrated", "nll_calibrated",
    "best_round", "best_val_f1", "threshold", "rounds",
    "total_bytes_uploaded", "rounds_to_90pct_final",
    "n_params_total", "n_params_trainable",
    "latency_ms_per_sample", "latency_ms_per_batch",
    "accuracy_ci_low", "accuracy_ci_high",
]

CONFIG_KEYS = ["setting", "seed", "regime", "n_clients", "alpha",
               "modality_dropout", "fedlc_tau", "consistency_weight",
               "fusion_norm", "loss", "cbam",
               "backbone_trainable", "aggregate_bn", "data_dir"]


def load_runs(root: Path) -> pd.DataFrame:
    rows = []
    for metrics_path in sorted(root.glob("*/metrics.json")):
        run_dir = metrics_path.parent
        cfg_path = run_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

        row = {"run": run_dir.name, "run_dir": str(run_dir)}
        for k in CONFIG_KEYS:
            row[k] = cfg.get(k, metrics.get(k))
        for k in SCALARS:
            v = metrics.get(k)
            row[k] = v if isinstance(v, (int, float, bool)) or v is None else np.nan
        rows.append(row)

    if not rows:
        raise SystemExit(f"no */metrics.json under {root}")
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    numeric = [c for c in SCALARS if c in runs.columns]
    grp = runs.groupby(["regime", "setting"], dropna=False)
    out = grp[numeric].agg(["mean", "std", "count"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out = out.reset_index()

    # collapse the multi-indexed "count" columns into one n_runs
    n_col = [c for c in out.columns if c.endswith("_count")]
    out["n_runs"] = out[n_col[0]] if n_col else 0
    out = out.drop(columns=n_col)

    meta = grp.agg(n_clients=("n_clients", "mean"),
                   alpha=("alpha", "mean"),
                   modality_dropout=("modality_dropout", "mean")).reset_index()
    return out.merge(meta, on=["regime", "setting"])


def markdown_table(summary: pd.DataFrame) -> str:
    cols = [("setting", "Setting"), ("n_runs", "Seeds"),
            ("f1_mean", "F1"), ("f1_std", "F1 sd"),
            ("auroc_mean", "AUROC"), ("auroc_std", "AUROC sd"),
            ("csi_mean", "CSI"), ("recall_mean", "Recall"),
            ("precision_mean", "Precision"), ("far_mean", "FAR"),
            ("ece_mean", "ECE"), ("ece_calibrated_mean", "Cal ECE"), ("nse_mean", "NSE"),
            ("latency_ms_per_sample_mean", "ms/sample"),
            ("total_bytes_uploaded_mean", "Bytes")]
    available = [(k, label) for k, label in cols if k in summary.columns]

    lines = ["| " + " | ".join(label for _, label in available) + " |",
             "|" + "|".join("---" for _ in available) + "|"]
    for regime, block in summary.groupby("regime", sort=True):
        lines.append(f"| **{regime}** |" + " |" * (len(available) - 1))
        for _, r in block.sort_values("f1_mean", ascending=False).iterrows():
            cells = []
            for key, _ in available:
                v = r.get(key)
                if key == "setting":
                    cells.append(str(v))
                elif key == "n_runs":
                    cells.append(f"{int(v)}")
                elif key == "total_bytes_uploaded_mean":
                    cells.append(f"{v / 1e6:.1f} MB" if pd.notna(v) else "—")
                elif "latency" in key:
                    cells.append(f"{v:.2f}" if pd.notna(v) else "—")
                elif key.endswith("_std"):
                    cells.append(f"{v:.3f}" if pd.notna(v) else "—")
                else:
                    cells.append(f"{v:.3f}" if pd.notna(v) else "—")
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pool_rounds(root: Path) -> pd.DataFrame:
    frames = []
    for rounds_path in sorted(root.glob("*/rounds.csv")):
        cfg = json.loads((rounds_path.parent / "config.json").read_text(encoding="utf-8"))
        df = pd.read_csv(rounds_path)
        df["setting"] = cfg.get("setting")
        df["regime"] = cfg.get("regime")
        df["seed"] = cfg.get("seed")
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    all_rounds = pd.concat(frames, ignore_index=True)
    keep = ["f1", "auroc", "recall", "precision", "csi", "ece", "bytes_uploaded"]
    agg = all_rounds.groupby(["regime", "setting", "round"])[keep].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def pool_subsets(root: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(root.glob("*/subsets.csv")):
        cfg = json.loads((p.parent / "config.json").read_text(encoding="utf-8"))
        df = pd.read_csv(p)
        df["setting"] = cfg.get("setting")
        df["regime"] = cfg.get("regime")
        df["seed"] = cfg.get("seed")
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    all_sub = pd.concat(frames, ignore_index=True)
    agg = all_sub.groupby(["regime", "setting", "subset", "n_modalities"])[
        ["f1", "f1_frozen", "auroc", "recall", "precision"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def claims(runs: pd.DataFrame, summary: pd.DataFrame) -> dict:
    """Numbers the manuscript is allowed to quote, with provenance."""
    out: dict = {}

    best = summary.loc[summary["f1_mean"].idxmax()]
    out["best_f1"] = dict(setting=best["setting"], regime=best["regime"],
                          mean=round(float(best["f1_mean"]), 4),
                          sd=round(float(best["f1_std"]), 4) if pd.notna(best["f1_std"]) else None,
                          n=int(best["n_runs"]))

    for regime, block in summary.groupby("regime"):
        block = block.sort_values("f1_mean", ascending=False)
        out.setdefault("ranking", {})[regime] = block[
            ["setting", "f1_mean", "auroc_mean", "csi_mean"]].round(4).to_dict("records")

    paired = runs.pivot_table(index=["regime", "seed"], columns="setting",
                              values="f1", aggfunc="mean")
    if {"heterofl", "fedavg_full"}.issubset(paired.columns):
        diff = (paired["heterofl"] - paired["fedavg_full"]).dropna()
        out["heterofl_minus_fedavg_full"] = dict(
            mean=round(float(diff.mean()), 4),
            n=int(diff.size),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
        )
    if {"heterofl_moddrop", "heterofl"}.issubset(paired.columns):
        diff = (paired["heterofl_moddrop"] - paired["heterofl"]).dropna()
        out["moddrop_minus_heterofl"] = dict(
            mean=round(float(diff.mean()), 4), n=int(diff.size),
            wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))
    if {"heterofl_moddrop", "fedrolex"}.issubset(paired.columns):
        diff = (paired["heterofl_moddrop"] - paired["fedrolex"]).dropna()
        out["moddrop_minus_fedrolex"] = dict(
            mean=round(float(diff.mean()), 4), n=int(diff.size),
            wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))

    out["runs"] = runs[["run", "regime", "setting", "seed", "f1", "auroc", "csi",
                        "n_params_trainable", "latency_ms_per_sample"]
                       ].round(4).to_dict("records")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", type=Path)
    ap.add_argument("--out", default="results", type=Path)
    args = ap.parse_args()

    runs = load_runs(args.runs)
    summary = summarise(runs)

    args.out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out / "runs.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    (args.out / "summary.md").write_text(markdown_table(summary), encoding="utf-8")

    rounds = pool_rounds(args.runs)
    if not rounds.empty:
        rounds.to_csv(args.out / "rounds.csv", index=False)
    subsets = pool_subsets(args.runs)
    if not subsets.empty:
        subsets.to_csv(args.out / "subsets.csv", index=False)

    (args.out / "claims.json").write_text(
        json.dumps(claims(runs, summary), indent=2, default=str), encoding="utf-8")

    print(f"[ok] {len(runs)} runs from {args.runs}")
    print(summary[["regime", "setting", "n_runs", "f1_mean", "auroc_mean"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
