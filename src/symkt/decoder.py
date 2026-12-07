"""Public inference interface for a single source/support/query episode."""

import numpy as np

from ._kernels import as_features, kernel_bank, structured_predict


def involution(indices, size, name):
    indices = np.asarray(indices)
    if (indices.shape != (size,) or not np.issubdtype(indices.dtype, np.integer)
            or not np.array_equal(np.sort(indices), np.arange(size))
            or not np.array_equal(indices[indices], np.arange(size))):
        raise ValueError(f"{name} must be a zero-based self-inverse permutation of length {size}")
    return indices


def extract_paired_features(epochs, mirror, source_transform, encode):
    """Use the same fitted source transform and frozen encoder for both views.

    The caller supplies inference-mode callables and fits source_transform
    using source trials. Reflection acts on the channel axis of raw epochs.
    """
    epochs = np.asarray(epochs)
    if epochs.ndim != 3:
        raise ValueError("epochs must have shape [trials, channels, samples]")
    mirror = involution(mirror, epochs.shape[1], "mirror")
    return tuple(as_features(encode(source_transform(view))) for view in
                 (epochs, epochs[:, mirror, :]))


def _labels(y, size, classes, name):
    y = np.asarray(y)
    if y.shape != (size,) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"{name} must contain one integer per trial")
    if (y < 0).any() or (y >= classes).any():
        raise ValueError(f"{name} contains a class outside [0, {classes})")
    return y


def prepare_episode(source_h, source_ht, source_y, support_h, support_ht, support_y,
                    query_h, query_ht, permutation):
    p = np.asarray(permutation)
    if p.ndim != 1 or len(p) < 2:
        raise ValueError("At least two classes are required")
    p = involution(p, len(p), "permutation")
    originals = tuple(map(as_features, (source_h, support_h, query_h)))
    reflected = tuple(map(as_features, (source_ht, support_ht, query_ht)))
    if any(x.shape != y.shape for x, y in zip(originals, reflected)):
        raise ValueError("Original and reflected features must have matching shapes")
    if any(x.shape[1:] != originals[0].shape[1:] for x in originals):
        raise ValueError("All feature tensors must share the feature/time axes")
    ns, nc, nq = map(len, originals)
    if ns < 2 or not nq or not originals[0].shape[1] or not originals[0].shape[2]:
        raise ValueError("Need at least two source trials, one query, and nonempty features")
    sy = _labels(source_y, ns, len(p), "source_y")
    cy = _labels(support_y, nc, len(p), "support_y")
    if nc and np.bincount(cy, minlength=len(p)).min() < 2:
        raise ValueError("Calibrated SymKT requires at least two support trials per class")
    return np.concatenate(originals), np.concatenate(reflected), sy, cy, p


def decode(source_h, source_ht, source_y, support_h, support_ht, support_y,
           query_h, query_ht, permutation):
    """Return class scores, predictions, shared scores and gate diagnostics.

    Trials can have shape [N, D] or [N, D, L]. Pass equal-sized empty support
    arrays and an empty integer label array for the uncalibrated shared fit.
    """
    h, ht, sy, cy, p = prepare_episode(
        source_h, source_ht, source_y, support_h, support_ht, support_y,
        query_h, query_ht, permutation)
    ns = len(sy)
    support = np.arange(ns, ns + len(cy))
    query = np.arange(ns + len(cy), len(h))
    bank = kernel_bank(h, ht, ns, controls=False)
    readouts, diagnostics = structured_predict(bank, ns, sy, support, cy, query, p)
    scores = readouts["reakt_complete"]
    prediction = (scores[:, 1] >= scores[:, 0]).astype(int) if len(p) == 2 else scores.argmax(axis=1)
    return {
        "scores": scores,
        "prediction": prediction,
        "shared_scores": readouts["structured_shared"],
        "gate": diagnostics,
    }
