"""
Paired comparisons with intervals and tests, from saved predictions.

Two methods, because they answer different questions:

* **Across seeds** — for every pair of methods, the per-seed test-F1 difference
  is summarised by a percentile bootstrap over seeds. With five seeds this
  interval is wide, which is itself worth reporting.
* **Across samples** — for a pair of runs at the same seed, each test sample
  contributes a paired difference in correctness. Those differences are
  correlated within a catchment, so the bootstrap resamples *catchments*, not
  samples. This has enough power to detect small but consistent differences
  that a five-seed Wilcoxon cannot.

    python -m experiments.paired_tests --runs runs --out results

Writes `results/paired_tests.csv` and prints the pairs that exclude zero.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _load_runs(root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(root.glob("*/metrics.json")):
        cfg_p = p.parent / "config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
        m = json.loads(p.read_text(encoding="utf-8"))
        rows.append(dict(run_dir=str(p.parent), run=p.parent.name,
                         setting=cfg.get("setting"), regime=cfg.get("regime"),
                         seed=cfg.get("seed"), f1=m.get("f1"),
                         auroc=m.get("auroc"),
                         threshold=m.get("threshold", 0.5)))
    return pd.DataFrame(rows)


def _preds(run_dir: str) -> pd.DataFrame | None:
    p = Path(run_dir) / "predictions.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return df.sort_values("sample_id").reset_index(drop=True)


def _cluster_bootstrap(diff: np.ndarray, clusters: np.ndarray,
                       n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Percentile CI and two-sided p for the mean of `diff`, resampling clusters."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    index = {c: np.flatnonzero(clusters == c) for c in uniq}
    means = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        vals = np.concatenate([diff[index[c]] for c in draw])
        means[b] = vals.mean()
    lo, hi = np.quantile(means, [0.025, 0.975])
    p = 2.0 * min((means <= 0).mean(), (means >= 0).mean())
    return float(lo), float(hi), float(min(p, 1.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", type=Path)
    ap.add_argument("--out", default="results", type=Path)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    runs = _load_runs(args.runs)
    if runs.empty:
        raise SystemExit(f"no runs under {args.runs}")

    try:
        from scipy.stats import wilcoxon
    except Exception:                                   # scipy is optional
        wilcoxon = None

    rows = []
    for regime, block in runs.groupby("regime", dropna=False):
        settings = sorted(block.setting.dropna().unique())
        for a, b in itertools.combinations(settings, 2):
            ra = block[block.setting == a].set_index("seed")
            rb = block[block.setting == b].set_index("seed")
            common = sorted(set(ra.index) & set(rb.index))
            if not common:
                continue

            seed_diffs = (ra.loc[common, "f1"] - rb.loc[common, "f1"]).dropna()
            if seed_diffs.empty:
                continue
            rng = np.random.default_rng(0)
            boot = rng.choice(seed_diffs.to_numpy(), size=(args.n_boot, len(seed_diffs)),
                              replace=True).mean(axis=1)
            ci_lo, ci_hi = np.quantile(boot, [0.025, 0.975])

            w_p = None
            if wilcoxon is not None and len(seed_diffs) >= 5 and seed_diffs.abs().sum() > 0:
                try:
                    w_p = float(wilcoxon(seed_diffs.to_numpy()).pvalue)
                except Exception:
                    w_p = None

            # sample-level paired difference at matching seeds
            sample_lo = sample_hi = sample_p = None
            n_samples = 0
            diffs, clusters = [], []
            for sd in common:
                da = _preds(ra.loc[sd, "run_dir"])
                db = _preds(rb.loc[sd, "run_dir"])
                if da is None or db is None:
                    continue
                merged = da.merge(db, on="sample_id", suffixes=("_a", "_b"))
                if merged.empty:
                    continue
                thr_a = float(ra.loc[sd, "threshold"])
                thr_b = float(rb.loc[sd, "threshold"])
                ca = merged["prob_a"] >= thr_a
                cb = merged["prob_b"] >= thr_b
                ya = merged["label_a"].astype(int)
                yb = merged["label_b"].astype(int)
                diffs.append((ca == ya).astype(float).to_numpy()
                             - (cb == yb).astype(float).to_numpy())
                clusters.append(merged["catchment_a"].to_numpy()
                                if "catchment_a" in merged
                                else merged["sample_id"].str.split("_").str[0].to_numpy())
                n_samples += len(merged)

            if diffs:
                sample_lo, sample_hi, sample_p = _cluster_bootstrap(
                    np.concatenate(diffs), np.concatenate(clusters), args.n_boot)

            rows.append(dict(
                regime=regime, setting_a=a, setting_b=b, n_seeds=len(common),
                mean_diff_f1=round(float(seed_diffs.mean()), 4),
                ci_low=round(float(ci_lo), 4), ci_high=round(float(ci_hi), 4),
                wilcoxon_p=(round(w_p, 4) if w_p is not None else None),
                n_samples=n_samples,
                acc_diff=round(float(np.concatenate(diffs).mean()), 4) if diffs else None,
                acc_ci_low=round(sample_lo, 4) if sample_lo is not None else None,
                acc_ci_high=round(sample_hi, 4) if sample_hi is not None else None,
                acc_p=round(sample_p, 4) if sample_p is not None else None,
            ))

    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "paired_tests.csv", index=False)

    print(f"[ok] {len(df)} pairs -> {args.out / 'paired_tests.csv'}")
    if not df.empty and "acc_p" in df:
        sig = df[(df.acc_p.notna()) & (df.acc_p < 0.05)]
        if not sig.empty:
            print("\nPairs whose sample-level accuracy difference excludes zero:")
            print(sig[["regime", "setting_a", "setting_b", "mean_diff_f1",
                       "acc_diff", "acc_ci_low", "acc_ci_high", "acc_p"]]
                  .to_string(index=False))
        else:
            print("No pair reaches a two-sided bootstrap p < 0.05 on test samples.")


if __name__ == "__main__":
    main()
