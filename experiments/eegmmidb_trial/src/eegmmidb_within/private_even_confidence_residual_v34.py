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

The gate constants are frozen before the confirmation run.  The gate is
quantile-matched between the balanced leave-two-out inner scores and the
full-support fit: the percentile of the inner threshold is applied to the
full-support score distribution before it is used on outer queries.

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


def _full_support_odd_scores(ko, n_source, source_y, support_y):
    """Return odd scores for the labelled support under the full fit."""
    from eegmmidb_within import private_even_residual_v23 as v23

    support = np.arange(len(support_y), dtype=np.int64)
    fit = v23.fit_odd(ko, n_source, source_y, support_y, support)
    target_ids = n_source + support
    return v23.predict_odd(ko, fit, target_ids)


def _quantile_matched_threshold(inner_odd, support_odd):
    """Map the inner threshold percentile onto the full-support scale."""
    inner_abs = np.abs(np.asarray(inner_odd, dtype=np.float64))
    support_abs = np.abs(np.asarray(support_odd, dtype=np.float64))
    inner_abs = inner_abs[np.isfinite(inner_abs)]
    support_abs = support_abs[np.isfinite(support_abs)]
    if inner_abs.size == 0 or support_abs.size == 0:
        raise FloatingPointError("Cannot calibrate an empty/nonfinite gate score distribution")
    inner_scale = max(float(np.median(inner_abs)), 1e-8)
    inner_threshold = float(GATE_MULTIPLIER * inner_scale)
    percentile = float(np.mean(inner_abs <= inner_threshold))
    percentile = float(np.clip(percentile, 0.0, 1.0))
    try:
        threshold = float(np.quantile(support_abs, percentile, method="linear"))
    except TypeError:
        threshold = float(np.quantile(support_abs, percentile, interpolation="linear"))
    return threshold, inner_threshold, percentile, inner_scale, float(np.median(support_abs))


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
    support_odd = _full_support_odd_scores(ko, n_source, source_y, support_y)
    threshold, inner_threshold, matched_percentile, inner_scale, support_scale = (
        _quantile_matched_threshold(odd_inner, support_odd)
    )

    query = np.arange(n_support, n_support + n_query, dtype=np.int64)
    odd, even = _fit_and_predict(
        ko,
        ke,
        n_source,
        source_y,
        support_y,
        np.arange(n_support, dtype=np.int64),
        query,
    )
    gate = np.abs(odd) <= threshold
    prediction = odd + AMPLITUDE * even * gate
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite V34 prediction")

    inner_gate = np.abs(odd_inner) <= threshold
    inner_signed = labels_inner > 0
    return prediction, odd, even, {
        "method": "confidence_conditioned_private_even_residual_v34",
        "amplitude": float(AMPLITUDE),
        "gate_multiplier": float(GATE_MULTIPLIER),
        "gate_scale": float(inner_scale),
        "gate_scale_full_support": float(support_scale),
        "inner_gate_threshold": float(inner_threshold),
        "gate_threshold_percentile_matched": float(matched_percentile),
        "gate_threshold": float(threshold),
        "query_gate_fraction": float(np.mean(gate)),
        "inner_gate_fraction": float(np.mean(np.abs(odd_inner) <= inner_threshold)),
        "support_gate_fraction": float(np.mean(np.abs(support_odd) <= threshold)),
        "inner_odd_accuracy": float(np.mean((odd_inner >= 0.0) == inner_signed)),
        "inner_corrected_accuracy": float(
            np.mean((odd_inner + AMPLITUDE * even_inner * inner_gate >= 0.0) == inner_signed)
        ),
        "support_selection": "balanced_leave_two_out_only",
        "threshold_calibration": "inner_to_full_support_empirical_quantile_matching",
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

