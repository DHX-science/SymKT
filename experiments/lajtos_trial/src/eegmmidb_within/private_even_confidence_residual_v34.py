"""Confidence-conditioned private-even residual transfer (development V34).

The shared reflection-odd predictor is frozen.  The private-even block is
used only as a residual correction when the frozen odd score is in a narrow
low-confidence region.  The threshold is obtained from labelled MI support
only, using balanced leave-two-out odd predictions; the outer query is never
used to fit or select the correction.

For the current binary EEGNet protocol this is the signed-score
specialisation of a multiclass rule: compute the shared class-margin, estimate
the private residual vector from support data, and release that residual only
when the shared margin is small.  The binary path is kept algebraically tied
to the existing V23 residual posterior so the comparison isolates the new
confidence-conditioned release rule.

The gate constants are frozen before the confirmation run:

    threshold = 0.25 * median(|odd_inner_score|)
    corrected_score = odd_score + even_residual * I(|odd_score| <= threshold)

This module is an exploratory candidate, not evidence of superiority until
the complete subject-level paired analysis is finished.
"""
from __future__ import annotations

from itertools import product

import numpy as np


GATE_MULTIPLIER = 0.25
AMPLITUDE = 1.0


def _fit_and_predict(ko, ke, n_source, source_y, support_y, support, query):
    from eegmmidb_within import private_even_residual_v23 as v23

    return v23.fit_and_predict(ko, ke, n_source, source_y, support_y, support, query)


def _inner_predictions(ko, ke, n_source, source_y, support_y):
    support = np.arange(len(support_y), dtype=np.int64)
    odd_rows, even_rows, labels = [], [], []
    for first, second in product(support[support_y == 0], support[support_y == 1]):
        held = np.array([first, second], dtype=np.int64)
        remain = support[(support != first) & (support != second)]
        odd, even = _fit_and_predict(
            ko, ke, n_source, source_y, support_y, remain, held
        )
        odd_rows.extend(odd.tolist())
        even_rows.extend(even.tolist())
        labels.extend((2 * support_y[held] - 1).tolist())
    return (
        np.asarray(odd_rows, dtype=np.float64),
        np.asarray(even_rows, dtype=np.float64),
        np.asarray(labels, dtype=np.float64),
    )


def predict(ko, ke, n_source, source_y, support_y, n_support, n_query):
    """Predict the binary confidence-conditioned residual model.

    Only ``support_y`` is accepted as target supervision.  Query labels and
    query-derived statistics are intentionally absent from this API.
    """
    support_y = np.asarray(support_y, dtype=np.int64)
    if support_y.shape != (n_support,):
        raise ValueError("Must pass exactly the support labels")
    if min(np.bincount(support_y, minlength=2)) < 2:
        raise ValueError("Need at least two examples per support class")

    odd_inner, even_inner, labels_inner = _inner_predictions(
        ko, ke, n_source, source_y, support_y
    )
    inner_abs = np.abs(odd_inner)
    inner_threshold = float(GATE_MULTIPLIER * max(float(np.median(inner_abs)), 1e-8))

    support = np.arange(n_support, dtype=np.int64)
    query = np.arange(n_support, n_support + n_query, dtype=np.int64)
    # Refit on the complete support set.  The threshold is transferred from
    # the inner leave-two-out score scale to the full-support score scale by
    # empirical quantile matching using support predictions only; query scores
    # are never used to estimate the threshold.
    odd_support, _ = _fit_and_predict(
        ko, ke, n_source, source_y, support_y, support, support
    )
    odd, even = _fit_and_predict(
        ko, ke, n_source, source_y, support_y, support, query
    )
    quantile = float(np.mean(inner_abs <= inner_threshold))
    threshold = float(np.quantile(np.abs(odd_support), quantile))
    threshold = max(threshold, 1e-8)
    gate = np.abs(odd) <= threshold
    prediction = odd + AMPLITUDE * even * gate
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite V34 prediction")

    inner_gate = inner_abs <= inner_threshold
    inner_signed = labels_inner > 0
    return prediction, odd, even, {
        "method": "confidence_conditioned_private_even_residual_v34",
        "amplitude": float(AMPLITUDE),
        "gate_multiplier": float(GATE_MULTIPLIER),
        "gate_scale": float(threshold / max(GATE_MULTIPLIER, 1e-8)),
        "gate_threshold": float(threshold),
        "inner_gate_threshold": float(inner_threshold),
        "quantile_match_probability": float(quantile),
        "full_support_odd_score_median": float(np.median(np.abs(odd_support))),
        "query_gate_fraction": float(np.mean(gate)),
        "inner_gate_fraction": float(np.mean(inner_gate)),
        "inner_odd_accuracy": float(np.mean((odd_inner >= 0.0) == inner_signed)),
        "inner_corrected_accuracy": float(
            np.mean((odd_inner + AMPLITUDE * even_inner * inner_gate >= 0.0) == inner_signed)
        ),
        "support_selection": "balanced_leave_two_out_only",
        "query_used_for_selection": False,
        "private_centering": "MI support only",
        "shared_odd_score_coefficient": 1.0,
        "shared_odd_kernel_unchanged": True,
        "k_class_rule": "class-margin gated vector residual; binary signed-score specialization",
    }


def synthetic_preflight() -> None:
    rng = np.random.default_rng(20261030)
    ko = rng.normal(size=(14, 14)); ko = ko @ ko.T
    ke = rng.normal(size=(14, 14)); ke = ke @ ke.T
    source_y = np.array([0, 1] * 4, dtype=np.int64)
    support_y = np.array([0, 1, 0, 1], dtype=np.int64)
    result, _, _, meta = predict(
        ko, ke, len(source_y), source_y, support_y, len(support_y), 2
    )
    if result.shape != (2,) or not np.isfinite(result).all():
        raise RuntimeError("V34 synthetic preflight failed")
    if meta["query_used_for_selection"]:
        raise RuntimeError("V34 selection claims query use")

