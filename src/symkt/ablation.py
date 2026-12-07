"""Matched readout and symmetry-mapping controls used in the paper."""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits

from . import _kernels as kernels
from .cli import INPUTS
from .decoder import involution, prepare_episode

METHODS = (
    "reakt_complete", "matched_mirror_augmentation", "direct_double_view",
    "structured_shared", "structured_no_gate", "channel_only", "label_only",
    "random_pairs", "identity",
)

def random_pair_map(mirror, seed=20261125):
    """Re-pair the exchangeable channels using the manuscript's control."""
    mirror = np.asarray(mirror)
    size = len(mirror)
    mirror = involution(mirror, size, "mirror")
    result = np.arange(size)
    movable = np.flatnonzero(mirror != result)
    left, right = np.random.default_rng(seed).permutation(movable).reshape(-1, 2).T
    result[left], result[right] = right, left
    return result


def small_controls(kernels, h, ht, hr, source_y, support, uy, query, permutation):
    ns = len(source_y)
    bank = kernels.kernel_bank(h, ht, ns)
    random_bank = kernels.kernel_bank(h, hr, ns)
    full, _ = kernels.matched_controls(bank, ns, source_y, support, uy, query, permutation)
    label_identity = np.arange(len(permutation))
    zeros = np.zeros_like(bank["h"])
    train = np.r_[np.arange(ns), support]
    labels = np.r_[source_y, uy]
    for name, km, kp, perm in (
        ("channel_only", bank["odd"], bank["even"], label_identity),
        ("label_only", zeros, bank["h"], permutation),
        ("random_pairs", random_bank["odd"], random_bank["even"], permutation),
        ("identity", zeros, bank["h"], label_identity),
    ):
        b, em, ep = kernels.label_geometry(perm)
        fit = kernels.SharedFit(km, kp, train, np.sqrt(2) * b[labels], ns, em, ep)
        full[name] = np.sqrt(2) * fit.predict(query) @ b.T
    return {name: full[name] for name in METHODS}


def source_bandwidths(features):
    return np.asarray([
        max(float(np.median(pdist(group, "sqeuclidean"), overwrite_input=True)), 1e-8)
        for group in features.transpose(1, 0, 2)
    ])


def odd_scale(source, bandwidths):
    norms = np.einsum("ngt,ngt->ng", source, source)
    return max(float((-np.expm1(-2 * norms / bandwidths) / 2).mean()), 1e-8)


def fill_kernel(out, x, y, bandwidths, odd=False, scale=1.0, device="cpu"):
    """Use row blocks so the working matrix fits the cross-subject replay host."""
    if device == "cuda":
        import torch

        left = torch.from_numpy(np.ascontiguousarray(x.transpose(1, 0, 2))).to(device=device, dtype=torch.float32)
        right = torch.from_numpy(np.ascontiguousarray(y.transpose(1, 0, 2))).to(device=device, dtype=torch.float32)
        right2 = right.square().sum(dim=2)[:, None, :]
        bw = torch.as_tensor(bandwidths, device=device, dtype=torch.float32)[:, None, None]
        for start in range(0, len(x), 256):
            portion = slice(start, start + 256)
            v = left[:, portion, :]
            norms = v.square().sum(dim=2)[:, :, None] + right2
            dot = 2 * (v @ right.transpose(1, 2))
            same = ((norms - dot).clamp_min_(0).div_(-2 * bw)).exp_()
            if odd:
                same -= ((norms + dot).clamp_min_(0).div_(-2 * bw)).exp_()
                same *= .5
            out[portion] = (same.mean(dim=0, dtype=torch.float64) / scale).cpu().numpy()
        return out
    for feature, bandwidth in enumerate(bandwidths):
        left = np.ascontiguousarray(x[:, feature])
        right = np.ascontiguousarray(y[:, feature])
        reverse = -right if odd else None
        divisor = len(bandwidths) * scale * (2 if odd else 1)
        for start in range(0, len(x), 224):
            portion = slice(start, start + 224)
            values = cdist(left[portion], right, "sqeuclidean")
            values *= -0.5 / bandwidth
            np.exp(values, out=values)
            if odd:
                opposite = cdist(left[portion], reverse, "sqeuclidean")
                opposite *= -0.5 / bandwidth
                np.exp(opposite, out=opposite)
                values -= opposite
            values /= divisor
            if feature == 0:
                out[portion] = values
            else:
                out[portion] += values
    return out


def fit_selected(gram, values, support, ridge):
    """Solve for the coefficients and only the inverse entries used by calibration."""
    matrix = np.asarray(gram, order="F")
    assert matrix is gram
    matrix.flat[:: len(matrix) + 1] += ridge
    factor = cho_factor(matrix, lower=True, overwrite_a=True, check_finite=False)
    rhs = np.zeros((len(matrix), len(support) + 1), dtype=float, order="F")
    rhs[:, 0] = values
    rhs[support, np.arange(1, len(support) + 1)] = 1.
    solution = cho_solve(factor, rhs, overwrite_b=True, check_finite=False)
    return solution[:, 0], solution[support, 1:]


def one_kernel(x, y, bandwidths, odd=False, scale=1., device="cpu"):
    result = np.empty((len(x), len(y)), dtype=float, order="F")
    return fill_kernel(result, x, y, bandwidths, odd, scale, device)


def scalar_binary(x, q, bw, target, support, odd=False, scale=1., device="cpu"):
    alpha, inv = fit_selected(one_kernel(x, x, bw, odd, scale, device), target, support, 1.)
    residuals = alpha[support] / np.diag(inv)
    return one_kernel(q, x, bw, odd, scale) @ alpha + residuals.mean()


def large_binary_controls(kernels, h, ht, hr, source_y, support, uy, query, device="cpu"):
    ns = len(source_y)
    n = ns + len(uy)
    support_positions = np.arange(ns, n)
    train = np.r_[np.arange(ns), support]
    labels = (2 * np.r_[source_y, uy] - 1).astype(float)
    orig, reflected = h[train], ht[train]
    oq, rq = h[query], ht[query]
    odd, even = (orig - reflected) / 2, (orig + reflected) / 2
    odd_q, even_q = (oq - rq) / 2, (oq + rq) / 2
    odd_bw, even_bw = source_bandwidths(odd[:ns]), source_bandwidths(even[:ns])
    scale = odd_scale(odd[:ns], odd_bw)
    gram = one_kernel(odd, odd, odd_bw, True, scale, device)
    support_k = gram[ns:, :].copy()
    alpha, inverse_support = fit_selected(gram, labels, support_positions, 1.)
    del gram
    loo = alpha[ns:] / np.diag(inverse_support)
    raw = one_kernel(odd_q, odd, odd_bw, True, scale) @ alpha + loo.mean()
    raw_support = support_k @ alpha + loo.mean()
    support_even = one_kernel(even[ns:], even[ns:], even_bw)
    row_mean, grand_mean = support_even.mean(axis=0), support_even.mean()
    centered = support_even - row_mean[:, None] - row_mean[None, :] + grand_mean
    beta = np.linalg.solve(centered + np.eye(len(uy)), loo)
    cross = one_kernel(even_q, even[ns:], even_bw)
    correction = (cross - cross.mean(axis=1, keepdims=True) - row_mean + grand_mean) @ beta
    held, _ = kernels.balanced_holdouts(uy, 0)
    inner = []
    for deleted in held:
        keep = np.setdiff1d(np.arange(len(uy)), deleted)
        block = inverse_support[np.ix_(deleted, deleted)]
        weights = np.linalg.solve(block, alpha[ns:][deleted])
        cross_inv = inverse_support[np.ix_(keep, deleted)]
        kept_alpha = alpha[ns:][keep] - cross_inv @ weights
        kept_diag = np.diag(inverse_support)[keep] - (cross_inv * np.linalg.solve(block, cross_inv.T).T).sum(axis=1)
        inner.extend(np.abs(labels[ns:][deleted] - weights + (kept_alpha / kept_diag).mean()))
    q_inner = np.mean(np.asarray(inner) <= .25 * max(float(np.median(inner)), 1e-8))
    tau = max(float(np.quantile(np.abs(raw_support), q_inner)), 1e-8)
    scores = {
        "reakt_complete": raw + (np.abs(raw) <= tau) * correction,
        "structured_shared": raw,
        "structured_no_gate": raw + correction,
        "channel_only": scalar_binary(even, even_q, even_bw, labels, support_positions, device=device),
        "label_only": np.full(len(query), labels[ns:].mean()),
    }
    random = (orig - hr[train]) / 2
    random_q = (oq - hr[query]) / 2
    random_bw = source_bandwidths(random[:ns])
    scores["random_pairs"] = scalar_binary(
        random, random_q, random_bw, labels, support_positions,
        odd=True, scale=odd_scale(random[:ns], random_bw), device=device,
    )
    h_bw = source_bandwidths(orig[:ns])
    aug = np.empty((2 * n, 2 * n), dtype=float, order="F")
    fill_kernel(aug[:n, :n], orig, orig, h_bw, device=device)
    fill_kernel(aug[n:, n:], reflected, reflected, h_bw, device=device)
    fill_kernel(aug[:n, n:], orig, reflected, h_bw, device=device)
    aug[n:, :n] = aug[:n, n:].T
    oq_h = one_kernel(oq, orig, h_bw)
    rq_r = one_kernel(rq, reflected, h_bw)
    oq_r = one_kernel(oq, reflected, h_bw)
    original_copy = aug[:n, :n].copy(order="F")
    a, selected_inverse = fit_selected(original_copy, labels, support_positions, 1.)
    scores["identity"] = oq_h @ a + (a[ns:] / np.diag(selected_inverse)).mean()
    del original_copy, a
    double = np.empty((n, n), dtype=float, order="F")
    np.add(aug[:n, :n], aug[n:, n:], out=double)
    double *= .5
    a, selected_inverse = fit_selected(double, labels, support_positions, 1.)
    scores["direct_double_view"] = ((oq_h + rq_r) / 2) @ a + (a[ns:] / np.diag(selected_inverse)).mean()
    del a, double
    positions = np.r_[support_positions, n + support_positions]
    alpha, selected_inverse = fit_selected(aug, np.r_[labels, -labels], positions, 2.)
    del aug
    residuals = []
    for i in range(len(uy)):
        pair = [i, i + len(uy)]
        residuals.append(np.linalg.solve(selected_inverse[np.ix_(pair, pair)], alpha[positions[pair]])[0])
    scores["matched_mirror_augmentation"] = oq_h @ alpha[:n] + oq_r @ alpha[n:] + np.mean(residuals)
    return {name: np.column_stack((-score, score)) for name, score in scores.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--large-binary", action="store_true", help="use blocked OpenBMI LOSO solver")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device != "cpu" and not args.large_binary:
        parser.error("CUDA is available with --large-binary")
    with np.load(args.features, allow_pickle=False) as bundle:
        h, ht, sy, cy, permutation = prepare_episode(**{key: bundle[key] for key in INPUTS})
        hr = np.concatenate([kernels.as_features(bundle[split + "_hr"])
                             for split in ("source", "support", "query")])
    if hr.shape != h.shape or not len(cy):
        parser.error("provide all random-reflection views and labeled calibration trials")
    support = np.arange(len(sy), len(sy) + len(cy))
    query = np.arange(len(sy) + len(cy), len(h))
    with threadpool_limits(limits=5, user_api="blas"):
        if args.large_binary:
            if permutation.tolist() != [1, 0]:
                parser.error("the large binary solver requires label permutation [1, 0]")
            scores = large_binary_controls(kernels, h, ht, hr, sy, support, cy, query, args.device)
        else:
            scores = small_controls(kernels, h, ht, hr, sy, support, cy, query, permutation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **scores)


if __name__ == "__main__":
    main()
