"""Metrics, thresholds, gains, calibration, bootstrap intervals, error analysis."""
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

from .config import RANDOM_STATE


def best_f1_threshold(y_true, proba):
    """Threshold that maximizes F1 for the failure class."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.nanargmax(f1[:-1])])


def evaluate(y_true, proba, threshold=0.5):
    """Threshold-free metrics plus accuracy / precision / recall / F1 at a given threshold."""
    y_true = np.asarray(y_true)
    pred = (proba >= threshold).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y_true, proba) if len(np.unique(proba)) > 1 else 0.5,
        "PR-AUC": average_precision_score(y_true, proba),
        "Brier": brier_score_loss(y_true, proba),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "threshold": threshold,
    }


def bootstrap_ci(y_true, proba, metric=average_precision_score, n_boot=500, alpha=0.05,
                 seed=RANDOM_STATE):
    """Percentile bootstrap interval of a metric (resampling test rows)."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = [metric(y_true[idx], proba[idx]) for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def paired_bootstrap_diff(y_true, proba_a, proba_b, metric=average_precision_score, n_boot=500,
                          seed=RANDOM_STATE):
    """Bootstrap distribution of metric(a) - metric(b) on the same resampled rows.

    Returns (mean difference, 2.5% quantile, 97.5% quantile, share of resamples where a > b).
    """
    y_true, a, b = np.asarray(y_true), np.asarray(proba_a), np.asarray(proba_b)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(metric(y_true[idx], a[idx]) - metric(y_true[idx], b[idx]))
    diffs = np.array(diffs)
    return float(diffs.mean()), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)), float((diffs > 0).mean())


def threshold_sweep(y_true, proba, thresholds=None):
    """Precision, recall, F1 and share flagged for a range of thresholds."""
    thresholds = np.linspace(0.02, 0.9, 89) if thresholds is None else thresholds
    y_true = np.asarray(y_true)
    rows = []
    for t in thresholds:
        pred = proba >= t
        rows.append({"threshold": t, "precision": precision_score(y_true, pred, zero_division=0),
                     "recall": recall_score(y_true, pred, zero_division=0),
                     "F1": f1_score(y_true, pred, zero_division=0), "flagged": pred.mean()})
    return pd.DataFrame(rows)


def gains_table(y_true, proba, n_bins=10):
    """Cumulative gains and lift by risk decile (decile 1 = highest predicted risk)."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)}).sort_values("p", ascending=False)
    df["decile"] = np.arange(len(df)) * n_bins // len(df) + 1
    t = df.groupby("decile").agg(n=("y", "size"), failures=("y", "sum"), failure_rate=("y", "mean"))
    t["cum_share_of_failures"] = t["failures"].cumsum() / t["failures"].sum()
    t["cum_share_checked"] = t["n"].cumsum() / t["n"].sum()
    t["lift"] = t["failure_rate"] / df["y"].mean()
    return t


def calibration_table(y_true, proba, n_bins=10):
    """Mean predicted probability vs observed failure rate in quantile bins."""
    obs, pred = calibration_curve(y_true, proba, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({"mean_predicted": pred, "observed": obs})


def group_metrics(df, col, min_size=300, y="failed", proba="proba", pred="pred"):
    """Failure rate, precision, recall and PR-AUC per value of `col`."""
    rows = []
    for value, g in df.groupby(col):
        if len(g) < min_size:
            continue
        tp = ((g[pred] == 1) & (g[y] == 1)).sum()
        rows.append({col: value, "n": len(g), "failure_rate": g[y].mean(),
                     "flagged": g[pred].mean(),
                     "precision": tp / max(g[pred].sum(), 1), "recall": tp / max(g[y].sum(), 1),
                     "PR-AUC": average_precision_score(g[y], g[proba]) if g[y].nunique() > 1 else np.nan})
    return pd.DataFrame(rows).set_index(col)


def grouped_permutation_importance(predict_proba, X, y, groups, n_repeats=3, seed=RANDOM_STATE):
    """Drop in PR-AUC when each group of columns is shuffled together (rows kept aligned)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    base = average_precision_score(y, predict_proba(X))
    rows = []
    for gname, cols in groups.items():
        scores = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
            scores.append(average_precision_score(y, predict_proba(shuffled)))
        rows.append({"feature": gname, "drop": base - np.mean(scores), "std": np.std(scores)})
    return pd.DataFrame(rows).set_index("feature").sort_values("drop", ascending=False)
