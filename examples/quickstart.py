"""Quick start: fit SCAN on the synthetic function f^(2) of the paper, on the CPU (a few minutes).

    python examples/quickstart.py

f^(2)(x) = x1 x2 + 2^(x3+x5+x6) + 2^(x3+x4+x5+x7) + sin(x7 sin(x8+x9)) + arccos(0.9 x10),
with 50 inputs of which 40 are pure noise. The script prints the test RMSE, the largest functional ANOVA
components found by SCAN (* = a true component), the component-selection AUROC for orders 1-3, and saves the
estimated main effect of x10 to examples/quickstart_main_effects.png.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # not needed after `pip install -e .`
from scan import component_importance, evaluate, purified_components, train_scan  # noqa: E402
from scan.synthetic import component_auroc_by_order, generate, true_components  # noqa: E402

# ---------------------------------------------------------------- data (inputs and response standardised)
x, y, f = generate(2, n=8000, seed=0, snr=5.0)
tr, va, te = slice(0, 6000), slice(6000, 7000), slice(7000, None)
x_mu, x_sd, y_mu, y_sd = x[tr].mean(0), x[tr].std(0), y[tr].mean(), y[tr].std()
sx = ((x - x_mu) / x_sd).astype(np.float32)
sy = ((y - y_mu) / y_sd).astype(np.float32)

# ---------------------------------------------------------------- fit with temperature annealing
model = train_scan(sx[tr], sy[tr], sx[va], sy[va], task="regression", num_trees=150,
                   temperature=(3.0, 0.1), global_temperature=None,
                   epochs=200, lr=1e-2, weight_decay=1e-3, batch_size=512, device="cpu", seed=0, verbose=50)
print(f"\ntest RMSE: {evaluate(model, sx[te], sy[te]) * y_sd:.3f}   "
      f"(noise sd, the best achievable: {np.std(f) / np.sqrt(5):.3f})")

# ---------------------------------------------------------------- functional ANOVA components
comps = purified_components(model, sx[te][:500], sx[tr][:300], threshold=0.05, max_order=3)
truth = true_components(2)
print("\nlargest components ||f_S||   (* = true component, variables 1-indexed)")
for S, norm in component_importance(comps)[:12]:
    S1 = tuple(j + 1 for j in S)
    print(f"  {','.join(f'x{j}' for j in S1):<14} {norm * y_sd:.3f}  {'*' if S1 in truth else ''}")

scores = {tuple(j + 1 for j in S): n for S, n in component_importance(comps)}
auroc = component_auroc_by_order(scores, 2)
print("\ncomponent-selection AUROC:  " + "   ".join(f"order {o}: {a:.3f}" for o, a in auroc.items()))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("\n(matplotlib not installed: skipping the plot)")

j = 9                                                   # x10 (0-indexed 9): true main effect arccos(0.9 x10)
grid = np.linspace(-1, 1, 200)
xg = np.tile(x[tr][:1], (len(grid), 1))
xg[:, j] = grid
est = purified_components(model, ((xg - x_mu) / x_sd).astype(np.float32), sx[tr][:300],
                          threshold=0.05, max_order=1).get((j,), np.zeros(len(grid))) * y_sd
true = np.arccos(0.9 * grid)
fig, ax = plt.subplots(figsize=(4.5, 3.2))
ax.plot(grid, est, label="SCAN")
ax.plot(grid, true - np.arccos(0.9 * x[tr][:, j]).mean(), "k--", label="truth (centred)")
ax.set(title="main effect of $x_{10}$", xlabel="$x_{10}$")
ax.legend()
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "quickstart_main_effects.png")
fig.savefig(out, dpi=120)
print(f"\nsaved {out}")
