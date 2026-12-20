<div align="center">

# SCAN

**Neural Additive Networks for Scalable High-Order Component Selection and Estimation**

[Seokhun Park](https://parkseokhun.github.io), Kunwoong Kim, Yongdai Kim

[![arXiv](https://img.shields.io/badge/arXiv-2611.30452-b31b1b.svg)](https://arxiv.org/abs/2611.30452)
![Python](https://img.shields.io/badge/python-%E2%89%A53.9-3776ab.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A51.13-ee4c2c.svg)

<img src="assets/scan_graph.png" width="440" alt="SCAN: each module selects a few input variables through softmax weights; edge width is the selection weight">

</div>

---

SCAN (Scalable Component Additive Network) is an **interpretable neural network whose prediction decomposes into
functional ANOVA components of any order**

$$f(\mathbf{x}) = \beta_0 + \sum_j f_j(x_j) + \sum_{j \lt k} f_{jk}(x_j, x_k) + \sum_{j \lt k \lt l} f_{jkl}(x_j, x_k, x_l) + \cdots$$

without enumerating the exponentially many candidate interactions. Each module learns **which variables it uses**,
so high-order interactions are found automatically and the model scales to thousands of inputs.

- 🧩 **Interpretable**: after training, the purified components $`f_S`$ are computed exactly from the modules and can be plotted.
- 🔍 **Selects components of any order**: main effects, pairwise and higher-order interactions, chosen by the data.
- ⚡ **Scalable**: memory-efficient fused forward/backward; works when $`p`$ is in the thousands.
- 🌡️ **Dual temperature annealing**: one temperature controls the order of each module, another the number of variables the whole model uses.
- 🤝 **Seed ensembles are again SCANs** (`SCAN.merge`), so ensembles stay interpretable.

## How it works

SCAN is a sum of $`T`$ modules,

$$f_{\text{SCAN}}(\mathbf{x}) = \sum_{t=1}^{T} w_t\, h_t\Big(\sum_j \alpha_{j,t}\, \mathcal{B}_{j,t}(x_j)\Big), \qquad \alpha_{\cdot,t} = \text{softmax}(\Theta_t / \mathbb{T}),$$

where $`\mathcal{B}_{j,t}`$ is a smooth depth-1 tree on one variable and $`h_t`$ a sigmoid. The softmax weights
$`\alpha_{\cdot,t}`$ pick the variables of module $`t`$. As the temperature $`\mathbb{T}`$ is annealed, they become sparse and
each module ends up as a function of a few variables, i.e. one functional ANOVA component.

<p align="center">
  <img src="assets/architecture_full.png" width="720" alt="SCAN architecture: subnetworks with softmax selection weights, a sigmoid link, and the weighted sum of modules">
</p>

<p align="center">
  <img src="assets/annealing.png" width="820" alt="During training the temperature decreases, the effective order of the modules drops and the validation error stays low">
  <br><sub>Training on a synthetic function with 50 inputs: as the temperature decreases, the effective order of the modules falls from about 50 to 2 while the validation error stays flat.</sub>
</p>

## Installation

```bash
git clone https://github.com/ParkSeokhun/SCAN.git
cd SCAN
pip install -e .            # or: pip install -e ".[examples]" for the notebooks
```

Requirements: Python ≥ 3.9, PyTorch ≥ 1.13, NumPy, scikit-learn (and matplotlib for the examples). A GPU is optional.

## Quick start

Run the bundled example on the CPU (about 1 minute). It fits the paper's synthetic function $`f^{(2)}`$ with 50 inputs,
40 of which are pure noise:

```bash
python examples/quickstart.py
```

```text
test RMSE: 0.985   (noise sd, the best achievable: 0.899)

largest components ||f_S||   (* = true component, variables 1-indexed)
  x3             1.103  *
  x5             1.024  *
  x4             0.578  *
  x7             0.553  *
  x10            0.539  *
  x6             0.518  *
  x3,x5          0.405  *
  x3,x6          0.232  *
  x7,x9          0.228  *
  x7,x8          0.227  *
  ...
component-selection AUROC:  order 1: 0.875   order 2: 0.953   order 3: 1.000
```

or use the package directly:

```python
from scan import SCAN, train_scan, evaluate, purified_components, component_importance

# x_*: standardised inputs [n, p]; y_*: responses [n]
model = train_scan(x_train, y_train, x_val, y_val, task="regression", num_trees=200,
                   temperature=(3.0, 0.1),           # module temperature T: 3 -> 0.1
                   global_temperature=(3.0, 0.03),   # global temperature T_g: 3 -> 0.03 (None: no feature prior)
                   epochs=500, lr=1e-2, weight_decay=1e-3, device="cuda")
print("test RMSE", evaluate(model, x_test, y_test))

# purified functional ANOVA components up to order 3, evaluated on test inputs
comps = purified_components(model, x_test[:500], x_train[:300], threshold=0.05, max_order=3)
for S, norm in component_importance(comps)[:10]:
    print(S, norm)                                   # S: tuple of 0-indexed variables, norm: ||f_S||_{2,n}

# seed ensembles are again SCANs
ensemble = SCAN.merge([model_seed0, model_seed1, model_seed2])
```

## Results

**Synthetic function with 50 inputs** ([`examples/synthetic_example.ipynb`](examples/synthetic_example.ipynb)).
The true function has components of order 1 to 4 (e.g. $`x_1x_2`$, $`2^{x_3+x_5+x_6}`$, $`2^{x_3+x_4+x_5+x_7}`$).
SCAN ranks the true components first: component-selection AUROC **0.985 / 1.000 / 1.000** for orders 1 / 2 / 3.
A 5-seed ensemble reaches test RMSE 0.935 (the noise level is 0.897).

<p align="center"><img src="assets/synthetic_components.png" width="820" alt="Estimated main effect of x10 and the x1-x2 interaction against the truth"></p>

**California housing** ([`examples/california_housing.ipynb`](examples/california_housing.ipynb)).
Test RMSE (standardised) **0.504**, against 1.040 for linear regression and 0.465 for gradient boosting,
while every prediction is a readable sum of main effects and a few interactions.

<p align="center"><img src="assets/california_main_effects.png" width="900" alt="Main effects of longitude, latitude, median income and average occupancy on house value"></p>

<p align="center">
  <img src="assets/california_lat_long.png" width="420" alt="Latitude x longitude interaction on a grid with the districts overlaid">
  <br><sub>The latitude × longitude interaction, with the districts overlaid: location effects beyond the two main effects.</sub>
</p>

## Examples

| file | content |
|---|---|
| [`examples/quickstart.py`](examples/quickstart.py) | short CPU script: fit the synthetic function f⁽²⁾ (50 inputs), list the recovered components, component-selection AUROC, main-effect plot |
| [`examples/synthetic_example.ipynb`](examples/synthetic_example.ipynb) | synthetic function with known components: training, seed ensemble, component identification, component-selection AUROC by order, estimated vs. true components |
| [`examples/california_housing.ipynb`](examples/california_housing.ipynb) | real data: dual temperature annealing, comparison with linear regression and gradient boosting, main effects, latitude × longitude interaction |

## Package contents

| File | Contents |
|---|---|
| `scan/model.py` | `SCAN` module (memory-efficient fused forward/backward for large `p`, `SCAN.merge` for ensembles) |
| `scan/train.py` | `train_scan` (dual temperature annealing, best-validation-epoch selection), `predict`, `evaluate` |
| `scan/anova.py` | `purified_components` (functional ANOVA decomposition of a fitted SCAN), `component_importance` |
| `scan/synthetic.py` | synthetic functions f⁽¹⁾, f⁽²⁾, f⁽³⁾, their true components and the component-selection AUROC |

## Main options of `train_scan`

| Argument | Meaning |
|---|---|
| `task` | `"regression"` (MSE), `"binary"` (logistic loss, validation AUROC), `"multiclass"` (cross entropy, validation accuracy) |
| `num_trees` | number of modules `M` |
| `temperature` | `(T_0, T_end)` of the module temperature, or a float for a fixed `T` |
| `global_temperature` | `(T_g0, T_g_end)` of the feature-prior temperature, a float for a fixed `T_g`, or `None` for no feature prior |
| `anneal_frac`, `schedule` | fraction of epochs over which the temperatures are annealed (default 0.6), `"geometric"` / `"linear"` / `"cosine"` |
| `fused`, `chunk_size` | memory-efficient computation of the modules; set `chunk_size` (e.g. 1024) when `p` is in the thousands |

## Related

- [ANOVA-TPNN](https://github.com/ParkSeokhun/ANOVA-TPNN): Tensor Product Neural Networks for Functional ANOVA Model (ICML 2025).
- [Bayesian-TPNN](https://github.com/ParkSeokhun/Bayesian-TPNN): Bayesian Neural Networks for Functional ANOVA Model (ICLR 2026).
- [ANOVA-BART](https://github.com/ParkSeokhun/ANOVA-BART): Bayesian additive regression trees for the functional ANOVA model.

## Citation

```bibtex
@article{park2026scan,
  title   = {{SCAN}: Neural Additive Networks for Scalable High-Order Component Selection and Estimation},
  author  = {Park, Seokhun and Kim, Kunwoong and Kim, Yongdai},
  journal = {arXiv preprint arXiv:2611.30452},
  year    = {2026}
}
```
