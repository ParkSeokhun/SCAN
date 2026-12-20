from itertools import combinations

import numpy as np
import torch


@torch.no_grad()
def purified_components(model, x_eval, x_bg, threshold=0.01, max_order=3, chunk=512):
    """
    Functional ANOVA (purified) components f_U, |U| <= max_order, of a single-output SCAN, assuming independent inputs.

    Each module M_t(x) = h_t(sum_{j in S_t} alpha_{j,t} B_{j,t}(x_j)), with S_t = {j : alpha_{j,t} > threshold}
    (other alphas set to 0), is decomposed as
        f_U^{(t)} = sum_{V subset U} (-1)^{|U|-|V|} E[M_t(X) | X_V = x_V],
    where the conditional expectation is a Monte-Carlo average over background rows x_bg for the coordinates outside V.
    The components of the model are f_U = sum_t w_t f_U^{(t)}.

    x_eval: inputs where the components are evaluated; x_bg: background rows (e.g. a few hundred training rows).
    When max_order >= the largest module support, the components are complete:
        f(x) = E[f(X)] + sum_U f_U(x)   for the model with alpha_{j,t} <= threshold set to 0.
    Returns {U (0-indexed tuple): array of f_U(x_eval) of shape [n_eval]}.
    """
    device = model.theta.device
    x_eval, x_bg = (torch.as_tensor(v if torch.is_tensor(v) else np.asarray(v), dtype=torch.float32).to(device)
                    for v in (x_eval, x_bg))
    alpha = model.alpha()
    alpha = torch.where(alpha > threshold, alpha, torch.zeros_like(alpha))
    tau = torch.exp(model.log_tau)
    w = model.w[:, 0]
    comps = {}

    def contributions(x, t, S):
        s = torch.sigmoid((x[:, S] - model.b[t, S]) / torch.exp(model.log_gamma[t, S]))
        B = model.beta[t, S, 0, 0] * (1 - s) + model.beta[t, S, 1, 0] * s
        return B * alpha[t, S]                                           # [n, |S|]

    for t in range(model.num_trees):
        S = torch.where(alpha[t] > 0)[0]
        if len(S) == 0:
            continue
        ce, cb = contributions(x_eval, t, S), contributions(x_bg, t, S)
        Cb = cb.sum(1)                                                   # [n_bg]
        g = {(): torch.sigmoid(Cb / tau[t]).mean().expand(len(x_eval))}  # E[M_t]
        for size in range(1, min(len(S), max_order) + 1):
            subsets = list(combinations(range(len(S)), size))
            for i in range(0, len(subsets), chunk):
                block = torch.tensor(subsets[i:i + chunk], device=ce.device)       # [m, size]
                aE = ce[:, block].sum(-1)                                          # [n_eval, m]
                aB = cb[:, block].sum(-1)                                          # [n_bg, m]
                z = aE[:, None, :] + (Cb[:, None] - aB)[None, :, :]                # [n_eval, n_bg, m]
                vals = torch.sigmoid(z / tau[t]).mean(1)                           # [n_eval, m]
                for c, V in enumerate(subsets[i:i + chunk]):
                    g[V] = vals[:, c]
        # Moebius inversion f_U = sum_{V subset U} (-1)^{|U|-|V|} g_V over the subset lattice of S (bitmasks),
        # done in place bit by bit: s vectorised updates instead of ~3^s scalar additions.
        n_s, k = len(S), min(len(S), max_order)
        S_list = S.tolist()
        if n_s > 16:
            # Large support: the bitmask lattice does not fit in memory; f_U by direct inclusion-exclusion (k is small).
            for U in g:
                if len(U) == 0:
                    continue
                f = sum((-1) ** (len(U) - size) * g[V] for size in range(len(U) + 1) for V in combinations(U, size))
                key = tuple(S_list[j] for j in U)
                comps[key] = comps.get(key, 0) + w[t] * f
            continue
        G = torch.zeros(2 ** n_s, len(x_eval), device=ce.device)
        for V, val in g.items():
            G[sum(1 << j for j in V)] = val
        masks = torch.arange(2 ** n_s, device=ce.device)
        popcount = torch.zeros_like(masks)
        for i in range(n_s):
            popcount += (masks >> i) & 1
        valid = popcount <= k
        for i in range(n_s):
            sel = masks[valid & (((masks >> i) & 1) == 1)]
            G[sel] -= G[sel ^ (1 << i)]
        for V in g:
            if len(V) == 0:
                continue
            U = tuple(S_list[j] for j in V)
            comps[U] = comps.get(U, 0) + w[t] * G[sum(1 << j for j in V)]
    return {U: v.cpu().numpy() for U, v in comps.items()}


def component_importance(components):
    """Empirical L2 norms ||f_U||_{2,n} = sqrt(mean_i f_U(x_i)^2), as a list of (U, norm) sorted by decreasing norm."""
    return sorted(((U, float(np.sqrt(np.mean(v ** 2)))) for U, v in components.items()), key=lambda t: -t[1])
