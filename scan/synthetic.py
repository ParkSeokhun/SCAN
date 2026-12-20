"""
Synthetic regression functions f^(1), f^(2), f^(3) on X in R^50 (10 signal and 40 noise variables), their true
components, and the component-selection AUROC by order.

Following Tsang et al. (2017), the true components are read from the formulas: every additive term of f^(k) depends
jointly on a variable set V, and every non-empty subset S of V is a signal component. All other subsets are noise
components. Variables are 1-indexed (X1..X50), as in the paper.
"""
from itertools import combinations

import numpy as np
from sklearn.metrics import roc_auc_score

P = 50


def f1(x):
    x1, x2, x3, x4, x5, x7, x8, x9, x10 = (x[:, j - 1] for j in [1, 2, 3, 4, 5, 7, 8, 9, 10])
    return (np.pi ** (x1 * x2) * np.sqrt(2 * np.abs(x3))
            - np.arcsin(0.5 * x4)
            + np.log(np.abs(x3 + x5) + 1)
            + x9 / (1 + np.abs(x10)) * np.sqrt(x7 / (1 + np.abs(x8)))
            - x2 * x7)


def f2(x):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 = (x[:, j - 1] for j in range(1, 11))
    return (x1 * x2
            + 2 ** (x3 + x5 + x6)
            + 2 ** (x3 + x4 + x5 + x7)
            + np.sin(x7 * np.sin(x8 + x9))
            + np.arccos(0.9 * x10))


def f3(x):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 = (x[:, j - 1] for j in range(1, 11))
    return (np.tanh(x1 * x2 + x3 * x4) * np.sqrt(np.abs(x5))
            + np.exp(x5 + x6)
            + np.log((x6 * x7 * x8) ** 2 + 1)
            + x9 * x10
            + 1 / (1 + np.abs(x10)))


FUNCTIONS = {1: f1, 2: f2, 3: f3}

# variable sets of the additive terms of each function
TERMS = {
    1: [(1, 2, 3), (4,), (3, 5), (7, 8, 9, 10), (2, 7)],
    2: [(1, 2), (3, 5, 6), (3, 4, 5, 7), (7, 8, 9), (10,)],
    3: [(1, 2, 3, 4, 5), (5, 6), (6, 7, 8), (9, 10), (10,)],
}


def sample_x(k, n, rng):
    x = rng.uniform(-1, 1, size=(n, P))
    if k == 1:
        # X1, X2, X3, X6, X7, X9 ~ U(0,1);  X4, X5, X8, X10 ~ U(0.6,1);  X11..X50 ~ U(-1,1)
        for j in [1, 2, 3, 6, 7, 9]:
            x[:, j - 1] = rng.uniform(0, 1, size=n)
        for j in [4, 5, 8, 10]:
            x[:, j - 1] = rng.uniform(0.6, 1, size=n)
    return x


def generate(k, n=15000, seed=0, snr=5.0):
    """
    Returns (x [n, 50], y [n], f [n]) with y = f^(k)(x) + eps, eps ~ N(0, sd^2) and sd chosen so that
    Var(f) / sd^2 = snr (Var(f) estimated on the sample).
    """
    rng = np.random.default_rng(seed)
    x = sample_x(k, n, rng)
    f = FUNCTIONS[k](x)
    y = f + rng.normal(0, float(np.std(f) / np.sqrt(snr)), size=n)
    return x, y, f


def true_components(k, max_order=3):
    """Set of 1-indexed sorted tuples S with |S| <= max_order that are signal components of f^(k)."""
    out = set()
    for V in TERMS[k]:
        for size in range(1, min(len(V), max_order) + 1):
            out.update(combinations(sorted(V), size))
    return out


def component_auroc_by_order(scores, k, p=P, max_order=3):
    """
    scores: {S (1-indexed sorted tuple): importance, e.g. ||f_hat_S||_{2,n}}; subsets not in the dict score 0.
    Returns {order: AUROC of (score, signal indicator) over all S subset of [p] with |S| = order}.
    """
    truth = true_components(k, max_order)
    out = {}
    for order in range(1, max_order + 1):
        subsets = list(combinations(range(1, p + 1), order))
        s = np.array([scores.get(S, 0.0) for S in subsets])
        r = np.array([S in truth for S in subsets], dtype=int)
        out[order] = roc_auc_score(r, s)
    return out
