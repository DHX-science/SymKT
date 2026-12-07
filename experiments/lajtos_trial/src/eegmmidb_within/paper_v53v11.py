"""Portable v53+V11, extracted without importing side-effectful launchers."""

from __future__ import annotations
import numpy as np

PRIVATE_WEIGHT=0.25
RIDGE=1.0
TAU=4.0
CALIBRATION_SHRINK=5.0
ALPHA_MIN=-0.5
ALPHA_MAX=0.5

def distance_squared(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xnorm = np.sum(x * x, axis=1)
    ynorm = np.sum(y * y, axis=1)
    return np.maximum(xnorm[:, None] + ynorm[None, :] - 2.0 * (x @ y.T), 0.0)

def source_bandwidths(source: np.ndarray) -> np.ndarray:
    if source.ndim != 3 or len(source) < 3:
        raise ValueError("Expected source [trial, channel, token]")
    result = np.empty(source.shape[1], dtype=np.float64)
    for channel in range(source.shape[1]):
        d = distance_squared(source[:, channel, :], source[:, channel, :])
        upper = d[np.triu_indices(len(source), 1)]
        result[channel] = max(float(np.median(upper)), 1e-8)
    return result

def orbit_kernels(source_odd: np.ndarray, source_even: np.ndarray,
                  target_odd: np.ndarray, target_even: np.ndarray,
                  odd_bandwidth: np.ndarray, even_bandwidth: np.ndarray):
    odd = np.concatenate([source_odd, target_odd], axis=0)
    even = np.concatenate([source_even, target_even], axis=0)
    if odd.shape != even.shape:
        raise ValueError("Orbit feature shapes differ")
    ko = np.zeros((len(odd), len(odd)), dtype=np.float64)
    ke = np.zeros_like(ko)
    for channel in range(odd.shape[1]):
        values = odd[:, channel, :]
        same = distance_squared(values, values)
        opposite = distance_squared(values, -values)
        ko += 0.5 * (
            np.exp(-same / (2.0 * odd_bandwidth[channel]))
            - np.exp(-opposite / (2.0 * odd_bandwidth[channel]))
        ) / odd.shape[1]
        values_even = even[:, channel, :]
        ke += np.exp(-distance_squared(values_even, values_even)
                     / (2.0 * even_bandwidth[channel])) / even.shape[1]
    n_source = len(source_odd)
    odd_scale = max(float(np.mean(np.diag(ko)[:n_source])), 1e-8)
    even_scale = max(float(np.mean(np.diag(ke)[:n_source])), 1e-8)
    ko, ke = ko / odd_scale, ke / even_scale
    if not np.all(np.isfinite(ko)) or not np.all(np.isfinite(ke)):
        raise RuntimeError("Nonfinite orbit kernel")
    return ko, ke

def multitask_score(
    ko: np.ndarray,
    ke: np.ndarray,
    n_source: int,
    source_y: np.ndarray,
    target_y: np.ndarray,
    support: np.ndarray,
    query: np.ndarray,
    private_weight: float,
) -> np.ndarray:
    """The v53 source+target-support kernel ridge rule with a LOO intercept."""
    support = np.asarray(support, dtype=np.int64)
    query = np.asarray(query, dtype=np.int64)
    if np.intersect1d(support, query).size:
        raise ValueError("Support/query overlap")
    if set(np.unique(target_y[support]).tolist()) != {0, 1}:
        raise ValueError("MI support must contain both classes")

    source_ids = np.arange(n_source, dtype=np.int64)
    target_ids = n_source + support
    query_ids = n_source + query
    train_ids = np.concatenate([source_ids, target_ids])
    domains = np.concatenate([
        np.zeros(n_source, dtype=np.int8),
        np.ones(len(support), dtype=np.int8),
    ])
    shared_train = ko[np.ix_(train_ids, train_ids)]
    private_train = ke[np.ix_(train_ids, train_ids)] * (
        domains[:, None] == domains[None, :]
    )
    kernel_train = shared_train + float(private_weight) * private_train
    shared_query = ko[np.ix_(query_ids, train_ids)]
    private_query = np.zeros_like(shared_query)
    private_query[:, n_source:] = ke[np.ix_(query_ids, target_ids)]
    kernel_query = shared_query + float(private_weight) * private_query
    labels = np.concatenate([
        2 * np.asarray(source_y, dtype=np.int64) - 1,
        2 * target_y[support] - 1,
    ]).astype(np.float64)
    inverse = np.linalg.inv(kernel_train + RIDGE * np.eye(len(train_ids)))
    alpha = inverse @ labels
    diagonal = np.diag(inverse)[n_source:]
    if np.min(diagonal) <= 0.0:
        raise RuntimeError("Nonpositive LOO precision diagonal")
    intercept = float(np.mean(alpha[n_source:] / diagonal))
    scores = kernel_query @ alpha + intercept
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("Nonfinite v53 score")
    return scores

def strict_source_shrunk_kernel(source_even, target_even, source_y,
                                target_support_y, n_selected, tau=4.0):
    source = np.asarray(source_even, dtype=np.float64).reshape(len(source_even), -1)
    target = np.asarray(target_even, dtype=np.float64).reshape(len(target_even), -1)
    source_y = np.asarray(source_y, dtype=np.int64)
    target_support_y = np.asarray(target_support_y[:n_selected], dtype=np.int64)
    source_proto = np.stack([source[source_y == c].mean(axis=0) for c in (0, 1)])
    support = target[:n_selected]
    target_proto = np.stack([support[target_support_y == c].mean(axis=0) for c in (0, 1)])
    counts = np.asarray([(target_support_y == c).sum() for c in (0, 1)], dtype=np.float64)
    shrink = counts / (counts + float(tau))
    target_proto = shrink[:, None] * target_proto + (1.0 - shrink[:, None]) * source_proto
    within = source - source_proto[source_y]
    scale = np.sqrt(np.mean(within * within, axis=0))
    scale = np.maximum(scale, np.percentile(scale, 10) * 0.1 + 1e-8)

    def q(values, prototypes):
        distances = []
        for c in (0, 1):
            delta = (values - prototypes[c]) / scale
            distances.append(np.mean(delta * delta, axis=1))
        return np.exp(-0.5 * np.stack(distances, axis=1))

    q_source = q(source, source_proto)
    q_target = q(target, target_proto)
    k_source = q_source @ q_source.T
    k_target = q_target @ q_target.T
    source_scale = max(float(np.mean(np.diag(k_source))), 1e-8)
    k_source /= source_scale
    k_target /= source_scale  # critical: no target/query-dependent normalization
    n_source = len(source)
    result = np.zeros((n_source + len(target), n_source + len(target)), dtype=np.float64)
    result[:n_source, :n_source] = k_source
    result[n_source:, n_source:] = k_target
    if not np.isfinite(result).all():
        raise RuntimeError("Nonfinite strict-inductive prototype kernel")
    return result

def _target_prototype_kernel_for_loo(
    source_even: np.ndarray,
    target_even: np.ndarray,
    source_y: np.ndarray,
    target_y: np.ndarray,
    n_support: int,
    tau: float = TAU,
) -> np.ndarray:
    """Build a prototype kernel with the last target row as held-out query.

    ``target_even`` is ordered as remaining support rows followed by one query
    row.  Only the remaining support labels are passed to the prototype
    builder; the query label is deliberately set to an ignored placeholder.
    """
    return strict_source_shrunk_kernel(
        source_even, target_even, source_y, target_y, n_support, tau
    )

def _loo_calibrated_alpha(
    ko: np.ndarray,
    source_even: np.ndarray,
    target_even: np.ndarray,
    source_y: np.ndarray,
    target_y: np.ndarray,
    n_source: int,
    support: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit the private-even coefficient using only support LOO predictions."""
    support = np.asarray(support, dtype=np.int64)
    n_target = len(target_even)
    if len(support) < 4:
        raise RuntimeError("Too few MI support trials for LOO private calibration")
    zero = np.zeros_like(ko)
    odd_scores: list[float] = []
    even_scores: list[float] = []
    labels: list[int] = []
    for held in support.tolist():
        remaining = support[support != held]
        # The old odd kernel does not use target labels or target statistics;
        # using the full kernel here is equivalent to querying the held-out
        # support row against ME + remaining support.
        odd = multitask_score(
            ko, zero, n_source, source_y, target_y, remaining,
            np.asarray([held], dtype=np.int64), 0.0
        )[0]
        # Rebuild the prototype kernel so the held-out support row contributes
        # only as a query feature and not to either class prototype.
        ordered = np.concatenate([target_even[remaining], target_even[held:held + 1]], axis=0)
        ordered_y = np.concatenate([
            target_y[remaining], np.asarray([0], dtype=np.int64)
        ])
        ke_loo = _target_prototype_kernel_for_loo(
            source_even, ordered, source_y, ordered_y, len(remaining), TAU
        )
        even = multitask_score(
            np.zeros_like(ke_loo), ke_loo, n_source, source_y,
            ordered_y, np.arange(len(remaining), dtype=np.int64),
            np.asarray([len(remaining)], dtype=np.int64), 1.0
        )[0]
        odd_scores.append(float(odd))
        even_scores.append(float(even))
        labels.append(int(target_y[held]))

    odd_arr = np.asarray(odd_scores, dtype=np.float64)
    even_arr = np.asarray(even_scores, dtype=np.float64)
    signed = 2.0 * np.asarray(labels, dtype=np.float64) - 1.0
    # Ridge prior: preserve the frozen v53 weight unless support residuals
    # provide evidence for attenuation or amplification.  The regularizer is
    # scaled by observed even-score energy, making alpha dimensionless.
    energy = max(float(np.mean(even_arr * even_arr)), 1e-8)
    lam = CALIBRATION_SHRINK * energy
    numerator = float(np.dot(even_arr, signed - odd_arr) + lam * PRIVATE_WEIGHT)
    denominator = float(np.dot(even_arr, even_arr) + lam)
    alpha = float(np.clip(numerator / denominator, ALPHA_MIN, ALPHA_MAX))
    return alpha, odd_arr, even_arr

def predict_v53v11(source_odd, source_even, support_odd, support_even,
                   query_odd, query_even, source_y, support_y):
    """No query labels accepted. All fitted quantities use ME and MI support only."""
    source_y = np.asarray(source_y, dtype=np.int64)
    support_y = np.asarray(support_y, dtype=np.int64)
    if min(np.bincount(support_y, minlength=2)) < 2:
        raise ValueError("V11 support LOO requires at least two trials per class")
    target_odd = np.concatenate([support_odd, query_odd])
    target_even = np.concatenate([support_even, query_even])
    target_y = np.concatenate([support_y, np.zeros(len(query_odd), dtype=np.int64)])
    ko, _ = orbit_kernels(source_odd, source_even, target_odd, target_even,
                         source_bandwidths(source_odd), source_bandwidths(source_even))
    ns = len(source_y)
    support = np.arange(len(support_y), dtype=np.int64)
    query = np.arange(len(support_y), len(target_y), dtype=np.int64)
    alpha, loo_odd, loo_even = _loo_calibrated_alpha(
        ko, source_even, target_even, source_y, target_y, ns, support)
    ke = strict_source_shrunk_kernel(source_even, target_even, source_y,
                                    target_y, len(support), TAU)
    odd = multitask_score(ko, np.zeros_like(ko), ns, source_y, target_y, support, query, 0.0)
    even = multitask_score(np.zeros_like(ke), ke, ns, source_y, target_y, support, query, 1.0)
    scores = odd + alpha * even
    return scores, dict(alpha=alpha, tau=TAU, ridge=RIDGE, base_private_weight=PRIVATE_WEIGHT,
                        calibration_shrink=CALIBRATION_SHRINK, alpha_bounds=[ALPHA_MIN, ALPHA_MAX],
                        loo_odd_scores=loo_odd.tolist(), loo_even_scores=loo_even.tolist(),
                        outer_test_labels_used_for_fitting=False,
                        outer_test_features_used_for_statistics=False)
