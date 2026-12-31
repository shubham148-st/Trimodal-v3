"""
Classification, calibration and hydrological metrics.

Every number that reaches the paper comes from here, from a saved predictions
file. Thresholds are selected on the validation split and then applied, frozen,
to the test split; selecting a threshold on the data being reported would make
every headline F1 optimistic.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                   threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    precision = tp / (tp + fp + EPS)
    recall = tp / (tp + fn + EPS)
    f1 = 2 * precision * recall / (precision + recall + EPS)
    far = fp / (fp + tn + EPS)                       # false alarm ratio
    csi = tp / (tp + fn + fp + EPS)                  # critical success index
    acc = (tp + tn) / max(len(y_true), 1)

    return dict(accuracy=float(acc), precision=float(precision),
                recall=float(recall), f1=float(f1), far=float(far),
                csi=float(csi), tp=tp, fp=fp, fn=fn, tn=tn,
                threshold=float(threshold), n=int(len(y_true)))


def auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_prob))


def choose_threshold(y_true: np.ndarray, y_prob: np.ndarray,
                     metric: str = "f1", grid: int = 199) -> float:
    """Pick a decision threshold on validation data only."""
    best_t, best_score = 0.5, -np.inf
    for t in np.linspace(0.01, 0.99, grid):
        score = binary_metrics(y_true, y_prob, t)[metric]
        if score > best_score:
            best_t, best_score = float(t), float(score)
    return best_t


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray,
                               bins: int = 15) -> float:
    """Expected calibration error with equal-width bins (counts reported too)."""
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (y_prob >= lo) & (y_prob < hi) if hi < 1.0 else (y_prob >= lo) & (y_prob <= hi)
        if not m.any():
            continue
        ece += m.mean() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((np.asarray(y_prob, float) - np.asarray(y_true, float)) ** 2))


def nll(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    p = np.clip(np.asarray(y_prob, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y_true, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def nse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    denom = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / (denom + EPS))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, float)
                                  - np.asarray(y_pred, float)) ** 2)))


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of the mean."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, v.size), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def full_report(y_true, y_prob, threshold, y_stage_true=None,
                y_stage_pred=None) -> dict[str, float]:
    out = binary_metrics(y_true, y_prob, threshold)
    out.update(auroc=auroc(y_true, y_prob), auprc=auprc(y_true, y_prob),
               ece=expected_calibration_error(y_true, y_prob),
               brier=brier(y_true, y_prob), nll=nll(y_true, y_prob))
    if y_stage_true is not None and y_stage_pred is not None:
        out.update(nse=nse(y_stage_true, y_stage_pred),
                   rmse=rmse(y_stage_true, y_stage_pred))
    return out
