"""Participant-level aggregation for cross-task transfer."""
from collections import Counter
from itertools import product

import numpy as np
from scipy.stats import rankdata, wilcoxon


def fold_average(frames, classification_metrics):
    """Compute metrics per held-out fold, retaining total confusion counts."""
    counts = Counter()
    scores = []
    for frame in frames:
        metrics = classification_metrics(frame.y_true.to_numpy(), frame.y_pred.to_numpy(),
                                         frame.score.to_numpy())
        for name in ("tn", "fp", "fn", "tp", "n_trials"):
            counts[name] += metrics.pop(name)
        scores.append(metrics)
    if not scores or any(row.keys() != scores[0].keys() for row in scores):
        raise ValueError("Expected a complete set of comparable test folds")
    return {**counts, **{k: float(np.mean([row[k] for row in scores])) for k in scores[0]}}


def signed_rank_p(delta):
    """Two-sided signed ranks, enumerating signs for up to 12 nonzero pairs."""
    delta = np.asarray(delta)
    nonzero = delta[delta != 0]
    if not len(nonzero):
        return 1.0
    if len(nonzero) <= 12:
        ranks = rankdata(np.abs(nonzero))
        observed = abs(ranks @ np.sign(nonzero))
        signs = np.array(list(product((-1, 1), repeat=len(nonzero))))
        return float(np.mean(np.abs(signs @ ranks) >= observed))
    return float(wilcoxon(nonzero, method="approx", alternative="two-sided").pvalue)
