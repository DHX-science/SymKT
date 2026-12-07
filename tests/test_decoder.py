"""Tests against the projector KRR formulation and the public split boundary."""

import numpy as np
import pytest

from symkt import decode, extract_paired_features
from symkt._kernels import SharedFit, kernel_bank, label_geometry, margin
from symkt.cli import synthetic_episode
from symkt.decoder import prepare_episode


@pytest.mark.parametrize("classes", [2, 4])
def test_shared_scores_equal_block_krr(classes):
    episode = synthetic_episode(classes)
    h, ht, sy, cy, p = prepare_episode(**episode)
    ns, nc = len(sy), len(cy)
    train, query = np.arange(ns + nc), np.arange(ns + nc, len(h))
    b, odd, even = label_geometry(p)
    bank = kernel_bank(h, ht, ns, controls=False)

    def block(rows, cols):
        return sum(np.kron(bank[name][np.ix_(rows, cols)], proj)
                   for name, proj in (("odd", odd), ("even", even)))

    targets = np.sqrt(2) * b[np.r_[sy, cy]]
    gram = block(train, train)
    full_inverse = np.linalg.inv(gram + np.eye(len(gram)))
    alpha = (full_inverse @ targets.ravel()).reshape(len(train), -1)
    residuals = []
    for i in range(ns, ns + nc):
        indices = np.arange(i * (classes - 1), (i + 1) * (classes - 1))
        residuals.append(np.linalg.solve(full_inverse[np.ix_(indices, indices)], alpha[i]))
    bias = np.mean(residuals, axis=0)
    prediction = (block(query, train) @ alpha.ravel()).reshape(len(query), -1)
    np.testing.assert_allclose(decode(**episode)["shared_scores"],
                               np.sqrt(2) * (prediction + bias) @ b.T, atol=1e-10)


def test_balanced_delete_matches_explicit_refit():
    h, ht, sy, cy, p = prepare_episode(**synthetic_episode(4))
    ns = len(sy)
    ids = np.arange(ns + len(cy))
    held = np.array([ns, ns + 4, ns + 8, ns + 12])
    kept = np.setdiff1d(ids, held)
    bank = kernel_bank(h, ht, ns, controls=False)
    b, odd, even = label_geometry(p)
    y = np.sqrt(2) * b[np.r_[sy, cy]]
    full = SharedFit(bank["odd"], bank["even"], ids, y, ns, odd, even)
    refit = SharedFit(bank["odd"], bank["even"], kept, y[kept], ns, odd, even)
    np.testing.assert_allclose(full.deleted_support_margins(held, b), margin(refit.predict(held), b))


def test_new_query_does_not_change_previous_predictions_or_tau():
    episode = synthetic_episode()
    first = decode(**episode)
    episode["query_h"] = np.concatenate([episode["query_h"], np.zeros((2, 3, 5))])
    episode["query_ht"] = np.concatenate([episode["query_ht"], np.ones((2, 3, 5))])
    second = decode(**episode)
    np.testing.assert_allclose(first["scores"], second["scores"][:-2])
    assert second["gate"]["tau"] == pytest.approx(first["gate"]["tau"])


def test_mirror_precedes_source_transform():
    epochs = np.arange(12).reshape(2, 3, 2)
    offset = np.array([10, 20, 30])[None, :, None]
    h, ht = extract_paired_features(epochs, [1, 0, 2], lambda x: x + offset, lambda x: x)
    np.testing.assert_array_equal(h, epochs + offset)
    np.testing.assert_array_equal(ht, epochs[:, [1, 0, 2], :] + offset)


@pytest.mark.parametrize("permutation", [[1, 2, 3, 0], [0, 0, 1, 2], [1., 0., 2., 3.]])
def test_reject_invalid_label_map(permutation):
    with pytest.raises(ValueError, match="self-inverse"):
        decode(**dict(synthetic_episode(), permutation=permutation))
