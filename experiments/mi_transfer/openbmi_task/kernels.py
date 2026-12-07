"""TASK's binary structured kernel and support-only calibration gate."""

from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def inverse(K, rho=1.0):
    return cho_solve(cho_factor(K + rho * np.eye(len(K)), lower=True), np.eye(len(K)))


def distances(x, y):
    return np.maximum((x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T, 0.0)


def as_features(h):
    h = np.asarray(h, dtype=np.float64)
    if h.ndim == 2:
        h = h[..., None]
    if h.ndim != 3 or not np.isfinite(h).all():
        raise ValueError("features must be [trials, features, time] or [trials, features]")
    return h


def bandwidths(source):
    z = as_features(source)
    if len(z) < 2:
        raise ValueError("at least two source trials are required")
    tri = np.triu_indices(len(z), 1)
    return np.asarray([max(float(np.median(distances(z[:, j], z[:, j])[tri])), 1e-8)
                       for j in range(z.shape[1])])


def feature_kernel(x, y, bw, odd=False):
    x, y = as_features(x), as_features(y)
    out = np.zeros((len(x), len(y)), dtype=np.float64)
    for j, value in enumerate(bw):
        k = np.exp(-distances(x[:, j], y[:, j]) / (2 * value))
        if odd:
            k = (k - np.exp(-distances(x[:, j], -y[:, j]) / (2 * value))) / 2
        out += k / len(bw)
    return out


def kernel_bank(h, ht, ns):
    h, ht = as_features(h), as_features(ht)
    if h.shape != ht.shape:
        raise ValueError("original and transformed feature shapes differ")
    zm, zp = (h - ht) / 2.0, (h + ht) / 2.0
    bm, bp, bh = bandwidths(zm[:ns]), bandwidths(zp[:ns]), bandwidths(h[:ns])
    km = feature_kernel(zm, zm, bm, odd=True)
    km /= max(float(np.diag(km)[:ns].mean()), 1e-8)
    kp = feature_kernel(zp, zp, bp)
    kp /= max(float(np.diag(kp)[:ns].mean()), 1e-8)
    kh = feature_kernel(h, h, bh)
    kr = feature_kernel(ht, ht, bh)
    khr = feature_kernel(h, ht, bh)
    return {"odd": km, "even": kp, "h": kh, "r": kr, "hr": khr, "double": (kh + kr) / 2.0}


def margin(scores, basis):
    values = np.sort(np.sqrt(2.0) * scores @ basis.T, axis=1)
    return (values[:, -1] - values[:, -2]) / 2.0


def binary_geometry():
    basis = np.asarray([[-1.0], [1.0]]) / np.sqrt(2.0)
    # Label swap acts as -1 on the one-dimensional contrast space.
    return basis, np.asarray([[1.0]]), np.asarray([[0.0]])


class SharedFit:
    def __init__(self, km, kp, train, targets, ns, em, ep, rho=1.0):
        self.train, self.ns, self.targets = np.asarray(train), int(ns), targets
        self.parts = []
        for kernel, projector in ((km, em), (kp, ep)):
            if np.linalg.norm(projector) < 1e-12:
                continue
            a = inverse(kernel[np.ix_(train, train)], rho)
            alpha = a @ targets @ projector
            self.parts.append((kernel, a, alpha))
        self.residual = sum(alpha / np.diag(a)[:, None] for _, a, alpha in self.parts)
        self.bias = self.residual[ns:].mean(0) if len(train) > ns else np.zeros(targets.shape[1])

    def predict(self, ids):
        return sum(kernel[np.ix_(ids, self.train)] @ alpha
                   for kernel, _, alpha in self.parts) + self.bias

    def deleted_support_margins(self, held, basis):
        held = np.asarray(held, int)
        kept = np.setdiff1d(np.arange(self.ns, len(self.train)), held)
        prediction = np.zeros((len(held), self.targets.shape[1]))
        bias = np.zeros(self.targets.shape[1])
        for _, a, alpha in self.parts:
            ah = a[np.ix_(held, held)]
            weights = np.linalg.solve(ah, alpha[held])
            prediction -= weights
            cross = a[np.ix_(kept, held)]
            remaining_alpha = alpha[kept] - cross @ weights
            remaining_diag = np.diag(a)[kept] - np.sum(cross * np.linalg.solve(ah, cross.T).T, axis=1)
            bias += (remaining_alpha / remaining_diag[:, None]).mean(0)
        return margin(prediction + self.targets[held] + bias, basis)


def balanced_holdouts(y, ns, maximum=64, seed=5101):
    groups = [np.flatnonzero(np.asarray(y) == c) + ns for c in (0, 1)]
    if min(len(g) for g in groups) < 2:
        raise ValueError("TASK gate needs at least two support trials per class")
    total = len(groups[0]) * len(groups[1])
    if total <= maximum:
        return np.asarray(list(product(*groups))), "all_balanced_combinations"
    rng = np.random.default_rng(seed)
    code = rng.choice(total, maximum, replace=False)
    ij = np.asarray(np.unravel_index(code, (len(groups[0]), len(groups[1])))).T
    return np.asarray([[groups[c][row[c]] for c in (0, 1)] for row in ij]), "sampled_balanced_combinations"


def task_predict(bank, ns, source_y, support, support_y, query, rho=1.0,
                 private_ridge=1.0, gate_multiplier=0.25, gate_seed=5101, max_inner=64):
    basis, em, ep = binary_geometry()
    train = np.r_[np.arange(ns), support].astype(int)
    labels = np.r_[source_y, support_y].astype(int)
    targets = np.sqrt(2.0) * basis[labels]
    fit = SharedFit(bank["odd"], bank["even"], train, targets, ns, em, ep, rho)
    raw = fit.predict(query)
    if not len(support):
        return np.sqrt(2.0) * raw @ basis.T, {"support_n": 0, "query_release": 0.0}

    ku = bank["even"][np.ix_(support, support)]
    kc = ku - ku.mean(0)[None, :] - ku.mean(1)[:, None] + ku.mean()
    beta = np.linalg.solve(kc + private_ridge * np.eye(len(ku)), fit.residual[ns:])
    kqu = bank["even"][np.ix_(query, support)]
    kqu = kqu - ku.mean(0)[None, :] - kqu.mean(1)[:, None] + ku.mean()
    correction = kqu @ beta

    held, mode = balanced_holdouts(support_y, ns, max_inner, gate_seed)
    inner = np.concatenate([fit.deleted_support_margins(row, basis) for row in held])
    inner_tau = gate_multiplier * max(float(np.median(inner)), 1e-8)
    q_inner = float(np.mean(inner <= inner_tau))
    support_margin = margin(fit.predict(support), basis)
    tau = max(float(np.quantile(support_margin, q_inner, method="linear")), 1e-8)
    release = margin(raw, basis) <= tau
    scores = np.sqrt(2.0) * (raw + release[:, None] * correction) @ basis.T
    return scores, {
        "support_n": int(len(support)), "q_inner": q_inner, "tau": tau,
        "inner_tau": inner_tau, "support_release": float(np.mean(support_margin <= tau)),
        "query_release": float(release.mean()), "inner_combinations": int(len(held)),
        "inner_mode": mode, "gate_seed": int(gate_seed), "gate_multiplier": gate_multiplier,
    }

