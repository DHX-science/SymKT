from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, probability: np.ndarray | None = None) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "tn": int(matrix[0, 0]),
        "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]),
        "tp": int(matrix[1, 1]),
        "n_trials": int(len(y_true)),
    }
    if probability is not None and len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, np.asarray(probability, dtype=float)))
    return result


def mean_confidence_interval(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float, float]:
    from scipy.stats import t

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    if len(values) == 1:
        return mean, mean, mean
    sem = float(values.std(ddof=1) / np.sqrt(len(values)))
    half_width = float(t.ppf((1 + confidence) / 2, df=len(values) - 1) * sem)
    return mean, mean - half_width, mean + half_width


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1:
        raise ValueError("Holm correction expects a one-dimensional array")
    if len(values) == 0:
        return values.copy()
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    total = len(values)
    for rank, original_index in enumerate(order):
        candidate = min(1.0, float(values[original_index]) * (total - rank))
        running = max(running, candidate)
        adjusted[original_index] = running
    return adjusted


def bh_fdr_adjust(p_values: np.ndarray) -> np.ndarray:
    """Benjamini--Hochberg false-discovery-rate adjustment."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1:
        raise ValueError("BH-FDR correction expects a one-dimensional array")
    if len(values) == 0:
        return values.copy()
    if not np.isfinite(values).all():
        raise ValueError("BH-FDR correction expects finite p-values")
    order = np.argsort(values)
    sorted_values = values[order]
    ranks = np.arange(1, len(values) + 1, dtype=float)
    candidates = sorted_values * len(values) / ranks
    adjusted_sorted = np.minimum.accumulate(candidates[::-1])[::-1]
    adjusted = np.empty(len(values), dtype=float)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def paired_wilcoxon_summary(values_a: np.ndarray, values_b: np.ndarray) -> dict[str, float | int]:
    from scipy.stats import rankdata, wilcoxon

    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    finite = np.isfinite(a) & np.isfinite(b)
    differences = a[finite] - b[finite]
    if len(differences) < 2:
        raise ValueError("Paired inference needs at least two subjects")
    mean, low, high = mean_confidence_interval(differences)
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        statistic = 0.0
        p_value = 1.0
        rank_biserial = 0.0
    else:
        result = wilcoxon(differences, zero_method="wilcox", alternative="two-sided", method="auto")
        statistic = float(result.statistic)
        p_value = float(result.pvalue)
        ranks = rankdata(np.abs(nonzero))
        positive = float(ranks[nonzero > 0].sum())
        negative = float(ranks[nonzero < 0].sum())
        rank_biserial = (positive - negative) / (positive + negative)
    return {
        "n_subjects": int(len(differences)),
        "mean_difference": mean,
        "mean_difference_ci95_low": low,
        "mean_difference_ci95_high": high,
        "median_difference": float(np.median(differences)),
        "wilcoxon_statistic": statistic,
        "p_raw": p_value,
        "rank_biserial": float(rank_biserial),
    }
