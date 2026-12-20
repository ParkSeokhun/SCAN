import numpy as np
import torch
import torch.nn as nn


class _BasisSum(torch.autograd.Function):
    """
    z[b,t,:] = sum_j alpha[t,j] * B_{j,t}(x[b,j]),  B = beta1 (1 - s) + beta2 s,  s = sigmoid((x - b) exp(-log_gamma)),
    computed as  sum_j alpha beta1  +  sum_j alpha (beta2 - beta1) s.
    Nothing of size [batch, T, p] is stored for backward: s is recomputed there and the gradients are evaluated in
    closed form over chunks of features, so the peak memory is about one [batch, T, chunk] block.
    """

    @staticmethod
    def forward(ctx, x, b, log_gamma, alpha, beta1, beta2, chunk):
        inv = torch.exp(-log_gamma)                                   # [T, p]
        A = alpha[..., None] * (beta2 - beta1)                        # [T, p, d]
        z = torch.einsum('tj,tjd->td', alpha, beta1).unsqueeze(0).repeat(x.shape[0], 1, 1)
        p = x.shape[1]
        step = chunk or p
        for i in range(0, p, step):
            sl = slice(i, i + step)
            s = torch.sigmoid((x[:, None, sl] - b[:, sl]) * inv[:, sl])
            z += torch.einsum('btj,tjd->btd', s, A[:, sl])
        ctx.save_for_backward(x, b, log_gamma, alpha, beta1, beta2)
        ctx.chunk = chunk
        return z

    @staticmethod
    def backward(ctx, gz):
        x, b, log_gamma, alpha, beta1, beta2 = ctx.saved_tensors
        inv = torch.exp(-log_gamma)
        delta = beta2 - beta1
        A = alpha[..., None] * delta
        gc = gz.sum(0)                                                # [T, d]
        gA = torch.empty_like(A)
        gb = torch.empty_like(b)
        glg = torch.empty_like(log_gamma)
        gx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        p = x.shape[1]
        step = ctx.chunk or p
        for i in range(0, p, step):
            sl = slice(i, i + step)
            u = (x[:, None, sl] - b[:, sl]) * inv[:, sl]              # [B, T, c]
            s = torch.sigmoid(u)
            gA[:, sl] = torch.einsum('btj,btd->tjd', s, gz)
            gu = torch.einsum('btd,tjd->btj', gz, A[:, sl]) * s * (1 - s)
            gb[:, sl] = -gu.sum(0) * inv[:, sl]
            glg[:, sl] = -(gu * u).sum(0)
            if gx is not None:
                gx[:, sl] = torch.einsum('btj,tj->bj', gu, inv[:, sl])
        galpha = (gA * delta).sum(-1) + torch.einsum('td,tjd->tj', gc, beta1)
        gdelta = gA * alpha[..., None]
        gbeta1 = alpha[..., None] * gc[:, None, :] - gdelta
        return gx, gb, glg, galpha, gbeta1, gdelta, None


class SCAN(nn.Module):
    """
    Scalable Component Additive Network.

    f(x)   = sum_t w_t M_t(x)
    M_t(x) = h_t( sum_j alpha_{j,t} B_{j,t}(x_j) )
    alpha_{.,t} = softmax(Theta_t / T)                      (feature_prior=False)
    alpha_{.,t} = softmax(Theta_t / T + g / T_g)            (feature_prior=True)
        T   : module-level temperature, controls the order |S_t| of each module
        g   : feature prior shared by all modules, T_g : global temperature, controls how many features the
              whole model uses
    B_{j,t}(x_j) = beta_{j,t,1} (1 - s) + beta_{j,t,2} s,   s = sigmoid((x_j - b_{j,t}) / gamma_{j,t})
    h_t(z) = sigmoid(z / tau_t)

    fused=True computes sum_j alpha_{j,t} B_{j,t}(x_j) with a closed-form backward that never stores the
    [batch, num_trees, in_features] basis tensor (same output, much less memory for large p); chunk_size bounds the
    number of features processed at once.
    The thresholds b and scales gamma are initialised from the first batch seen by the model (data-aware init).
    """

    def __init__(self, in_features, num_trees, out_dim=1, temperature=1.0,
                 feature_prior=False, global_temperature=1.0,
                 threshold_init_beta=1.0, threshold_init_cutoff=1.0, fused=True, chunk_size=None):
        super().__init__()
        self.in_features, self.num_trees, self.out_dim = in_features, num_trees, out_dim
        self.fused, self.chunk_size = fused, chunk_size
        # temperatures are buffers so that annealed / merged models keep them in the state_dict
        self.register_buffer("temperature", torch.tensor(float(temperature)))
        self.feature_prior = feature_prior
        if feature_prior:
            self.g = nn.Parameter(torch.zeros(in_features))
            self.register_buffer("global_temperature", torch.tensor(float(global_temperature)))
        self.threshold_init_beta, self.threshold_init_cutoff = threshold_init_beta, threshold_init_cutoff

        # Theta_t
        self.theta = nn.Parameter(torch.empty(num_trees, in_features))
        nn.init.uniform_(self.theta)
        # beta_{j,t,1}, beta_{j,t,2}
        self.beta = nn.Parameter(torch.empty(num_trees, in_features, 2, out_dim))
        nn.init.normal_(self.beta)
        # b_{j,t}, gamma_{j,t} = exp(log_gamma) > 0; nan until the data-aware initialisation
        self.b = nn.Parameter(torch.full([num_trees, in_features], float('nan')))
        self.log_gamma = nn.Parameter(torch.full([num_trees, in_features], float('nan')))
        # tau_t = exp(log_tau) > 0
        self.log_tau = nn.Parameter(torch.zeros(num_trees))
        # w_t
        self.w = nn.Parameter(torch.empty(num_trees, out_dim))
        nn.init.normal_(self.w, std=1.0 / np.sqrt(num_trees))
        # set to 1 once b, gamma have been initialised (saved in the state_dict)
        self._is_initialized_tensor = nn.Parameter(torch.tensor(0, dtype=torch.uint8), requires_grad=False)

    # ----------------------------------------------------------------------------------------------------------------
    # selection weights
    def set_temperature(self, temperature):
        self.temperature.fill_(float(temperature))

    def set_global_temperature(self, global_temperature):
        self.global_temperature.fill_(float(global_temperature))

    def selection_logits(self, temperature=None, global_temperature=None):
        T = self.temperature if temperature is None else temperature
        logits = self.theta / T
        if self.feature_prior:
            Tg = self.global_temperature if global_temperature is None else global_temperature
            logits = logits + self.g / Tg
        return logits

    def alpha(self):
        # [num_trees, in_features]
        return torch.softmax(self.selection_logits(), dim=-1)

    @torch.no_grad()
    def effective_order(self):
        """mean_t exp(entropy(alpha_{.,t})): average number of features a module effectively uses."""
        a = self.alpha()
        return torch.exp(-(a * torch.log(a + 1e-12)).sum(1)).mean().item()

    @torch.no_grad()
    def num_used_features(self, threshold=0.01):
        """Number of features with alpha_{j,t} > threshold in at least one module."""
        return int((self.alpha() > threshold).any(0).sum())

    @torch.no_grad()
    def module_supports(self, threshold=0.01):
        """
        S_t = {j : alpha_{j,t} > threshold}.
        Returns {S: [t, ...]} sorted by order (|S|) then by feature index (0-indexed features).
        """
        mask = (self.alpha() > threshold).cpu()
        supports = {}
        for t in range(self.num_trees):
            supports.setdefault(tuple(torch.where(mask[t])[0].tolist()), []).append(t)
        return dict(sorted(supports.items(), key=lambda kv: (len(kv[0]), kv[0])))

    # ----------------------------------------------------------------------------------------------------------------
    # forward
    def basis(self, x, cols=None):
        # [batch, num_trees, in_features (or len(cols)), out_dim]
        b, log_gamma, beta = self.b, self.log_gamma, self.beta
        if cols is not None:
            x, b, log_gamma, beta = x[:, cols], b[:, cols], log_gamma[:, cols], beta[:, cols]
        s = torch.sigmoid((x[:, None, :] - b) / torch.exp(log_gamma))[..., None]
        return beta[..., 0, :] * (1 - s) + beta[..., 1, :] * s

    def modules_output(self, x, alpha=None):
        # M_t(x): [batch, num_trees, out_dim]
        if alpha is None:
            alpha = self.alpha()
        # features with alpha_{j,t} = 0 in every module contribute nothing; skip them
        active = torch.where(alpha.amax(0) > 0)[0]
        cols = active if len(active) < self.in_features else slice(None)
        if self.fused:
            z = _BasisSum.apply(x[:, cols], self.b[:, cols], self.log_gamma[:, cols], alpha[:, cols],
                                self.beta[:, cols, 0, :], self.beta[:, cols, 1, :], self.chunk_size)
        else:
            z = torch.einsum('btpd,tp->btd', self.basis(x, cols), alpha[:, cols])
        return torch.sigmoid(z / torch.exp(self.log_tau)[None, :, None])

    def forward(self, x, alpha=None):
        # [batch, out_dim]; alpha can be given to evaluate the model with modified selection weights
        if not self._is_initialized_tensor.item():
            self.initialize(x)
        return torch.einsum('btd,td->bd', self.modules_output(x, alpha), self.w)

    @torch.no_grad()
    def initialize(self, x, eps=1e-6):
        """Data-aware initialisation of b (random percentiles of x_j) and gamma (spread of x_j around b)."""
        x_np = x.detach().cpu().numpy()
        q = 100 * np.random.beta(self.threshold_init_beta, self.threshold_init_beta,
                                 size=[self.num_trees, self.in_features])
        b = np.stack([np.percentile(x_np[:, j], q[:, j]) for j in range(self.in_features)], axis=1)
        self.b.data[...] = torch.as_tensor(b, dtype=x.dtype, device=x.device)
        gamma = np.percentile(np.abs(x_np[:, None, :] - b[None]), q=100 * min(1.0, self.threshold_init_cutoff), axis=0)
        gamma /= max(1.0, self.threshold_init_cutoff)
        self.log_gamma.data[...] = torch.log(torch.as_tensor(gamma, dtype=x.dtype, device=x.device) + eps)
        self._is_initialized_tensor.data[...] = 1

    # ----------------------------------------------------------------------------------------------------------------
    @staticmethod
    def merge(models):
        """
        (1/K) sum_k f_k(x) as a single SCAN with sum_k num_trees_k modules (e.g. an ensemble of seeds).
        Each model's temperatures / feature prior are folded into Theta (softmax(Theta/T + g/T_g) = softmax(Theta'/1)),
        so the merged model is a plain SCAN with T = 1.
        """
        m0 = models[0]
        merged = SCAN(m0.in_features, sum(m.num_trees for m in models), m0.out_dim, temperature=1.0,
                      threshold_init_beta=m0.threshold_init_beta, threshold_init_cutoff=m0.threshold_init_cutoff,
                      fused=m0.fused, chunk_size=m0.chunk_size)
        with torch.no_grad():
            merged.theta.copy_(torch.cat([m.selection_logits() for m in models]))
            for name in ["beta", "b", "log_gamma", "log_tau"]:
                getattr(merged, name).copy_(torch.cat([getattr(m, name) for m in models]))
            merged.w.copy_(torch.cat([m.w for m in models]) / len(models))
            merged._is_initialized_tensor.data[...] = 1
        return merged.to(m0.theta.device)

    def __repr__(self):
        extra = f", global_temperature={round(float(self.global_temperature), 6)}" if self.feature_prior else ""
        return "{}(in_features={}, num_trees={}, out_dim={}, temperature={}{})".format(
            self.__class__.__name__, self.in_features, self.num_trees, self.out_dim, round(float(self.temperature), 6), extra)
