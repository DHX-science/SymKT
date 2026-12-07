"""Kernel construction for the frozen Lajtos V34 evaluation.

This module only builds the shared odd and target-private even kernels. The
confidence-conditioned residual rule itself lives in
``private_even_confidence_residual_v34`` and is kept identical to the frozen
V34 handoff implementation.
"""
from __future__ import annotations

import numpy as np


def distance_squared(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xnorm = np.sum(x * x, axis=1)
    ynorm = np.sum(y * y, axis=1)
    return np.maximum(xnorm[:, None] + ynorm[None, :] - 2.0 * (x @ y.T), 0.0)


def source_bandwidths(source: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=np.float64)
    if source.ndim != 3 or len(source) < 3:
        raise ValueError("Expected source latent maps [trial, channel, token]")
    result = np.empty(source.shape[1], dtype=np.float64)
    for channel in range(source.shape[1]):
        d = distance_squared(source[:, channel, :], source[:, channel, :])
        upper = d[np.triu_indices(len(source), 1)]
        result[channel] = max(float(np.median(upper)), 1e-8)
    return result


def orbit_kernels(
    source_odd: np.ndarray,
    source_even: np.ndarray,
    target_odd: np.ndarray,
    target_even: np.ndarray,
    odd_bandwidth: np.ndarray,
    even_bandwidth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    odd = np.concatenate([source_odd, target_odd], axis=0).astype(np.float64, copy=False)
    even = np.concatenate([source_even, target_even], axis=0).astype(np.float64, copy=False)
    if odd.shape != even.shape:
        raise ValueError("Odd/even feature shapes differ")
    ko = np.zeros((len(odd), len(odd)), dtype=np.float64)
    ke = np.zeros_like(ko)
    for channel in range(odd.shape[1]):
        values = odd[:, channel, :]
        same = distance_squared(values, values)
        opposite = distance_squared(values, -values)
        ko += 0.5 * (
            np.exp(-same / (2.0 * float(odd_bandwidth[channel])))
            - np.exp(-opposite / (2.0 * float(odd_bandwidth[channel])))
        ) / odd.shape[1]
        values_even = even[:, channel, :]
        ke += np.exp(
            -distance_squared(values_even, values_even)
            / (2.0 * float(even_bandwidth[channel]))
        ) / even.shape[1]
    n_source = len(source_odd)
    odd_scale = max(float(np.mean(np.diag(ko)[:n_source])), 1e-8)
    even_scale = max(float(np.mean(np.diag(ke)[:n_source])), 1e-8)
    ko = ko / odd_scale
    ke = ke / even_scale
    if not np.isfinite(ko).all() or not np.isfinite(ke).all():
        raise RuntimeError("Nonfinite V34 kernel")
    return ko, ke
