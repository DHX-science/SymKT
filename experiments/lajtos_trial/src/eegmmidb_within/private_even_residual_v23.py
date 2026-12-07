"""Development V23: mean-free even residual posterior on a fixed odd predictor.

Notation: S = ME + labelled MI support; U = labelled MI support only.
The odd KRR fit (including its original LOO intercept) is unchanged.
For private even features phi, use phi_c(x) = phi(x)-mean_U phi.
Kc=H K_UU H is PSD, and the target-private residual posterior is
    h(x) = kc(x,U) (Kc + I)^-1 (y_U - f_odd(U)).
Prediction is f_odd(x)+a*h(x). a in {0,.25,1} is chosen by balanced
leave-two-out (one per class); BOTH fits are rebuilt inside each inner fold.
No query enters the centering, fitting, or selection. Constant even features
produce h=0 by construction. This is a development candidate, not a claim of
novelty or a guarantee of improvement.
"""
from itertools import product
import numpy as np

AMPLITUDES = (0.0, 0.25, 1.0)
RIDGE = 1.0


def fit_odd(ko, n_source, source_y, support_y, support):
    """Identical equations to legacy multitask_score(private_weight=0)."""
    support = np.asarray(support, dtype=np.int64)
    ids = np.r_[np.arange(n_source), n_source + support]
    labels = np.r_[2*np.asarray(source_y)-1, 2*np.asarray(support_y)[support]-1].astype(float)
    train = ko[np.ix_(ids, ids)]
    inverse = np.linalg.inv(train + RIDGE*np.eye(len(ids)))
    alpha = inverse @ labels
    intercept = float(np.mean(alpha[n_source:]/np.diag(inverse)[n_source:]))
    # For A = K + rho I and alpha = A^{-1} t, the exact zero-intercept
    # kernel-ridge leave-one-out residual is alpha_i / (A^{-1})_{ii}.
    # Retain the diagonal so the private-even branch is fitted to LOO
    # residuals rather than in-sample residuals.
    return ids, alpha, intercept, np.diag(inverse)


def predict_odd(ko, fit, global_query):
    ids, alpha, intercept, _ = fit
    return ko[np.ix_(global_query, ids)] @ alpha + intercept


def fit_even(ke, target_ids, residual):
    k = ke[np.ix_(target_ids, target_ids)]
    means = k.mean(axis=0)
    grand = float(k.mean())
    centered = k - means[None, :] - means[:, None] + grand
    centered = (centered + centered.T)/2
    beta = np.linalg.solve(centered + RIDGE*np.eye(len(k)), residual)
    return target_ids, means, grand, beta


def predict_even(ke, fit, global_query):
    ids, means, grand, beta = fit
    cross = ke[np.ix_(global_query, ids)]
    centered = cross - means[None, :] - cross.mean(axis=1, keepdims=True) + grand
    return centered @ beta


def fit_and_predict(ko, ke, n_source, source_y, support_y, support, query):
    target_ids = n_source + np.asarray(support)
    odd = fit_odd(ko, n_source, source_y, support_y, support)
    # These are training residuals in a fixed-mean KRR posterior, NOT OOF
    # scores. The outer inner-CV loop refits this entire estimator.
    # Exact LOO residuals for the MI-support rows in the combined ME+MI fit.
    # This is the Golub--Heath--Wahba identity for the zero-intercept KRR
    # smoother, with the fitted intercept retained only for prediction.
    residual = odd[1][n_source:] / odd[3][n_source:]
    even = fit_even(ke, target_ids, residual)
    query_ids = n_source + np.asarray(query)
    return predict_odd(ko, odd, query_ids), predict_even(ke, even, query_ids)


def predict(ko, ke, n_source, source_y, support_y, n_support, n_query):
    """Only support labels accepted; no query-label argument exists."""
    support_y = np.asarray(support_y, dtype=np.int64)
    if support_y.shape != (n_support,):
        raise ValueError('Must pass exactly the support labels')
    support = np.arange(n_support)
    if min(np.bincount(support_y, minlength=2)) < 2:
        raise ValueError('Balanced inner validation needs two examples per class')
    losses = []
    amplitudes = np.asarray(AMPLITUDES)
    for first, second in product(support[support_y == 0], support[support_y == 1]):
        held = np.array([first, second])
        remain = support[(support != first) & (support != second)]
        odd, even = fit_and_predict(ko, ke, n_source, source_y, support_y, remain, held)
        scores = odd[:, None] + even[:, None]*amplitudes
        losses.append(np.mean((scores-(2*support_y[held]-1)[:, None])**2, axis=0))
    risks = np.mean(losses, axis=0)
    # Deterministic ties prefer zero correction; selection is never based on
    # the outer query, published benchmark results, or subject identity.
    best = np.flatnonzero(risks <= np.min(risks) + 1e-12)[0]
    amplitude = float(amplitudes[best])
    query = np.arange(n_support, n_support+n_query)
    odd, even = fit_and_predict(ko, ke, n_source, source_y, support_y, support, query)
    prediction = odd + amplitude*even
    if not np.isfinite(prediction).all():
        raise FloatingPointError('Nonfinite posterior')
    return prediction, odd, even, {
        'amplitude': amplitude, 'inner_balanced_pair_mse': risks.tolist(),
        'amplitudes': list(AMPLITUDES), 'inner_pairs': len(losses),
        'ridge': RIDGE, 'query_used_for_selection': False,
        'private_centering': 'MI support only', 'shared_odd_score_coefficient': 1.0,
    }
