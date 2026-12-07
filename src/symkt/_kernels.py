"""Manuscript feature-wise kernels and projector-decomposed block KRR.

Two scalar inverses are algebraically equivalent to the full block inverse,
because E- and E+ are orthogonal projectors. No query labels are accepted.
"""
from itertools import product
import numpy as np
from scipy.linalg import cho_factor, cho_solve, helmert


def inverse(K, rho=1.):
    return cho_solve(cho_factor(K+rho*np.eye(len(K)), lower=True), np.eye(len(K)))


def contrast_basis(k):
    b = helmert(k).T
    b[:, 0] *= -1  # K=2 -> (-1,+1)/sqrt(2), exact manuscript convention.
    return b


def label_geometry(permutation, basis=None):
    p = np.asarray(permutation, dtype=int)
    k = len(p)
    if sorted(p) != list(range(k)) or not np.array_equal(p[p], np.arange(k)):
        raise ValueError('The main construction requires a label involution')
    b = contrast_basis(k) if basis is None else np.asarray(basis)
    if not np.allclose(b.T@b, np.eye(k-1)) or not np.allclose(b.sum(0), 0):
        raise ValueError('Invalid orthonormal contrast basis')
    q = b.T@np.eye(k)[p]@b
    return b, (np.eye(k-1)-q)/2, (np.eye(k-1)+q)/2


def distances(x, y):
    return np.maximum((x*x).sum(1)[:, None]+(y*y).sum(1)[None, :]-2*x@y.T, 0.)


def as_features(h):
    h = np.asarray(h, dtype=np.float64)
    if h.ndim == 2:
        h = h[..., None]
    if h.ndim != 3 or not np.isfinite(h).all():
        raise ValueError('Features must be finite [trial, feature, time] or [trial, feature]')
    return h


def bandwidths(source):
    z = as_features(source)
    if len(z) < 2:
        raise ValueError('At least two source trials required')
    tri = np.triu_indices(len(z), 1)
    return np.array([max(float(np.median(distances(z[:, j], z[:, j])[tri])), 1e-8)
                     for j in range(z.shape[1])])


def feature_kernel(x, y, bw, odd=False):
    x, y = as_features(x), as_features(y)
    out = np.zeros((len(x), len(y)))
    for j, v in enumerate(bw):
        a = np.exp(-distances(x[:, j], y[:, j])/(2*v))
        if odd:
            a = (a-np.exp(-distances(x[:, j], -y[:, j])/(2*v)))/2
        out += a/len(bw)
    return out


def kernel_bank(h, ht, ns, *, controls=True):
    """Source-only scales. Matched h/mirror/double-view share h bandwidths.

    Structured kernels use their own source-derived z-/z+ bandwidths as in
    the paper. This difference is explicit; it is not described as identical
    numerical bandwidths across different feature spaces.
    """
    h, ht = as_features(h), as_features(ht)
    if h.shape != ht.shape:
        raise ValueError('View geometry mismatch')
    zm, zp = (h-ht)/2, (h+ht)/2
    bm, bp = bandwidths(zm[:ns]), bandwidths(zp[:ns])
    km = feature_kernel(zm, zm, bm, True)
    km /= max(float(np.diag(km)[:ns].mean()), 1e-8)
    kp = feature_kernel(zp, zp, bp)
    kp /= max(float(np.diag(kp)[:ns].mean()), 1e-8)
    if not controls:
        return {'odd': km, 'even': kp}
    bh = bandwidths(h[:ns])
    kh = feature_kernel(h, h, bh)
    kr = feature_kernel(ht, ht, bh)
    khr = feature_kernel(h, ht, bh)
    return {'odd': km, 'even': kp, 'h': kh, 'r': kr, 'hr': khr,
            'double': (kh+kr)/2, 'bandwidth_odd': bm, 'bandwidth_even': bp,
            'bandwidth_h': bh}


def margin(f, b):
    scores = np.sqrt(2)*f@b.T
    s = np.sort(scores, axis=1)
    return (s[:, -1]-s[:, -2])/2


class SharedFit:
    def __init__(self, km, kp, train, targets, ns, em, ep, rho=1.):
        self.train, self.ns = np.asarray(train), ns
        self.parts = []
        self.t = targets
        for kernel, proj in ((km, em), (kp, ep)):
            if np.linalg.norm(proj) < 1e-12:
                continue
            a = inverse(kernel[np.ix_(train, train)], rho)
            alpha = a@targets@proj
            self.parts.append((kernel, a, alpha))
        self.residual = sum(alpha/np.diag(a)[:, None] for _, a, alpha in self.parts)
        self.bias = self.residual[ns:].mean(0) if len(train) > ns else np.zeros(targets.shape[1])

    def predict(self, ids, bias=True):
        f = sum(k[np.ix_(ids, self.train)]@alpha for k, _, alpha in self.parts)
        return f+self.bias if bias else f

    def deleted_support_margins(self, held, b):
        """Exact balanced-delete refit using Schur inverse downdates.

        Includes recomputed support-LOO intercept after deleting the block.
        """
        held = np.asarray(held)
        kept_u = np.setdiff1d(np.arange(self.ns, len(self.train)), held)
        prediction = np.zeros((len(held), self.t.shape[1]))
        bias = np.zeros(self.t.shape[1])
        for _, a, alpha in self.parts:
            ah = a[np.ix_(held, held)]
            weights = np.linalg.solve(ah, alpha[held])
            # t projected onto this part = K alpha + rho alpha; sum t below.
            prediction -= weights
            auh = a[np.ix_(kept_u, held)]
            ar_alpha = alpha[kept_u]-auh@weights
            ar_diag = np.diag(a)[kept_u]-np.sum(auh*np.linalg.solve(ah, auh.T).T, axis=1)
            bias += (ar_alpha/ar_diag[:, None]).mean(0)
        prediction += self.t[held]
        return margin(prediction+bias, b)


def balanced_holdouts(y, ns, max_combinations=64, seed=5101):
    groups = [np.flatnonzero(y == k)+ns for k in range(int(y.max())+1)]
    if min(map(len, groups)) < 2:
        raise ValueError('Gate requires at least two support trials per class')
    total = int(np.prod([len(g) for g in groups]))
    if len(groups) == 2 or total <= max_combinations:
        return np.asarray(list(product(*groups))), 'all_balanced_combinations'
    rng = np.random.default_rng(seed)
    # Deterministic sampling without replacement in mixed-radix index space.
    codes = rng.choice(total, max_combinations, replace=False)
    indices = np.array(np.unravel_index(codes, tuple(map(len, groups)))).T
    return np.array([[g[j] for g, j in zip(groups, row)] for row in indices]), 'sampled_balanced_combinations'


def structured_predict(bank, ns, source_y, support, support_y, query, permutation,
                       rho=1., private_ridge=1., gate_multiplier=.25,
                       gate_seed=5101, max_inner=64, basis=None):
    """support/query are global kernel indices; no query labels accepted."""
    b, em, ep = label_geometry(permutation, basis)
    train = np.r_[np.arange(ns), support].astype(int)
    targets = np.sqrt(2)*b[np.r_[source_y, support_y].astype(int)]
    fit = SharedFit(bank['odd'], bank['even'], train, targets, ns, em, ep, rho)
    f = fit.predict(query)
    output = {'structured_shared': np.sqrt(2)*f@b.T}
    if not len(support):
        output['reakt_complete'] = output['structured_shared']
        return output, {'query_release': 0., 'support_n': 0}
    ku = bank['even'][np.ix_(support, support)]
    kc = ku-ku.mean(0)[None, :]-ku.mean(1)[:, None]+ku.mean()
    beta = np.linalg.solve(kc+private_ridge*np.eye(len(ku)), fit.residual[ns:])
    kqu = bank['even'][np.ix_(query, support)]
    kqu = kqu-ku.mean(0)[None, :]-kqu.mean(1)[:, None]+ku.mean()
    correction = kqu@beta
    held, mode = balanced_holdouts(np.asarray(support_y), ns, max_inner, gate_seed)
    inner = np.concatenate([fit.deleted_support_margins(row, b) for row in held])
    inner_tau = gate_multiplier*max(float(np.median(inner)), 1e-8)
    qin = float(np.mean(inner <= inner_tau))
    sm = margin(fit.predict(support), b)
    tau = max(float(np.quantile(sm, qin, method='linear')), 1e-8)
    release = margin(f, b) <= tau
    output['structured_no_gate'] = np.sqrt(2)*(f+correction)@b.T
    output['reakt_complete'] = np.sqrt(2)*(f+release[:, None]*correction)@b.T
    return output, {'support_n': len(support), 'q_inner': qin, 'tau': tau,
                    'inner_tau': inner_tau, 'support_release': float(np.mean(sm <= tau)),
                    'query_release': float(release.mean()), 'inner_combinations': len(held),
                    'inner_mode': mode, 'gate_seed': gate_seed, 'gate_multiplier': gate_multiplier}


def scalar_readout(k, train, y, query, ns, b, rho=1.):
    a = inverse(k[np.ix_(train, train)], rho)
    alpha = a@(np.sqrt(2)*b[y])
    residual = alpha/np.diag(a)[:, None]
    bias = residual[ns:].mean(0) if len(train) > ns else np.zeros(b.shape[1])
    return np.sqrt(2)*(k[np.ix_(query, train)]@alpha+bias)@b.T


def matched_controls(bank, ns, sy, support, uy, query, permutation, **kw):
    result, diagnostic = structured_predict(bank, ns, sy, support, uy, query, permutation, **kw)
    b, _, _ = label_geometry(permutation)
    train = np.r_[np.arange(ns), support].astype(int)
    y = np.r_[sy, uy].astype(int)
    rho = kw.get('rho', 1.)
    for name, key in [('frozen_h_krr', 'h'), ('direct_double_view', 'double')]:
        result[name] = scalar_readout(bank[key], train, y, query, ns, b, rho)
    # Each original/reflected observation has weight 1/2: ridge is 2*rho.
    # Label permutation is applied to the augmented targets. Prediction uses h(x).
    kh, kr, khr = [bank[v][np.ix_(train, train)] for v in ('h', 'r', 'hr')]
    kg = np.block([[kh, khr], [khr.T, kr]])
    aug_targets = np.sqrt(2)*b[np.r_[y, np.asarray(permutation)[y]]]
    a = inverse(kg, 2*rho)
    alpha = a@aug_targets
    # Paired deletion excludes both views of each support trial; no self-view leakage.
    res = []
    for i in range(ns, len(train)):
        pair = [i, i+len(train)]
        res.append(np.linalg.solve(a[np.ix_(pair, pair)], alpha[pair])[0])
    bias = np.mean(res, axis=0) if res else np.zeros(b.shape[1])
    kquery = np.c_[bank['h'][np.ix_(query, train)], bank['hr'][np.ix_(query, train)]]
    result['matched_mirror_augmentation'] = np.sqrt(2)*(kquery@alpha+bias)@b.T
    # Historical source-only reference has a source-LOO intercept, with no MI labels.
    _, em, ep = label_geometry(permutation)
    sourcefit = SharedFit(bank['odd'],bank['even'],np.arange(ns),np.sqrt(2)*b[sy],ns,em,ep,rho)
    result['source_only_structured'] = np.sqrt(2)*(sourcefit.predict(query,False)+sourcefit.residual.mean(0))@b.T
    result['source_only_h_krr'] = scalar_readout(bank['h'],np.arange(ns),sy,query,ns,b,rho)
    return result, diagnostic
