"""
Benchmark audit: is the synthetic task learnable, and is it non-trivial?

Run this after `sim/generate_benchmark.py`. It answers the three questions a
reviewer will ask about a synthetic benchmark:

1. Is there signal at all?          -> AUROC of a linear/GBM probe per modality
2. Is the task trivial?             -> no single modality should reach AUROC 1.0
3. Is fusion non-redundant?         -> the joint probe should beat every single one

The probes are deliberately weak (logistic regression and a small histogram
gradient-boosting model on summary features), so the numbers here are a lower
bound on what the deep model can extract.

    python sim/audit_benchmark.py --data data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def patch_features(path: Path, grid: int = 8) -> np.ndarray:
    """Average-pool each band to a `grid`x`grid` map (128 features for 8x8x2)."""
    p = np.load(path).astype(np.float32)
    n = p.shape[0]
    step = n // grid
    out = p[: step * grid, : step * grid].reshape(grid, step, grid, step, p.shape[-1])
    return out.mean(axis=(1, 3)).reshape(-1)


def build_matrix(data: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    df = pd.read_csv(data / "alignment.csv")
    series = np.load(data / "series.npz", allow_pickle=False)
    order = pd.Series(np.arange(len(series["sample_id"])),
                      index=series["sample_id"])
    idx = order.loc[df.sample_id.to_numpy()].to_numpy()

    feats = {
        "rain": series["rain"][idx],
        "stage": series["stage"][idx],
        "patch": np.stack([patch_features(data / row.patch)
                           for _, row in df.iterrows()]),
        "flooded_frac": df[["flooded_frac"]].to_numpy(),
    }
    return df, feats


def probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    cv = GroupKFold(n_splits=5)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000))
    p_lr = cross_val_predict(lr, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
    gbm = HistGradientBoostingClassifier(max_depth=3, max_iter=120,
                                         learning_rate=0.08, random_state=0)
    p_gb = cross_val_predict(gbm, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
    p = 0.5 * (p_lr + p_gb)
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", type=Path)
    args = ap.parse_args()

    df, feats = build_matrix(args.data)
    y = df.label.to_numpy()
    groups = df.catchment_id.to_numpy()

    combos = {
        "rain": ["rain"],
        "stage": ["stage"],
        "patch": ["patch"],
        "flooded_frac": ["flooded_frac"],
        "rain+stage": ["rain", "stage"],
        "rain+stage+patch": ["rain", "stage", "patch"],
    }

    print(f"{'modalities':<20}{'AUROC':>8}{'AUPRC':>8}")
    print("-" * 36)
    results = {}
    for name, keys in combos.items():
        X = np.hstack([feats[k] for k in keys])
        auc, ap = probe(X, y, groups)
        results[name] = dict(auroc=round(auc, 4), auprc=round(ap, 4))
        print(f"{name:<20}{auc:>8.3f}{ap:>8.3f}")

    spread = (results["rain+stage+patch"]["auroc"]
              - max(results["rain"]["auroc"], results["stage"]["auroc"],
                    results["patch"]["auroc"]))
    print("-" * 36)
    print(f"fusion gain over best single modality: {spread:+.3f} AUROC")

    payload = dict(samples=int(len(df)),
                   positive_rate=round(float(y.mean()), 4),
                   probes=results,
                   fusion_gain=round(spread, 4),
                   note="grouped 5-fold CV by catchment; weak probes, lower bound")
    (args.data / "audit.json").write_text(json.dumps(payload, indent=2),
                                          encoding="utf-8")
    print(f"[ok] wrote {args.data / 'audit.json'}")


if __name__ == "__main__":
    main()
