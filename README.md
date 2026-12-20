<div align="center">

# SCAN

**Neural Additive Networks for Scalable High-Order Component Selection and Estimation**

[Seokhun Park](https://parkseokhun.github.io), Kunwoong Kim, Yongdai Kim

[![arXiv](https://img.shields.io/badge/arXiv-2611.30452-b31b1b.svg)](https://arxiv.org/abs/2611.30452)
![Python](https://img.shields.io/badge/python-%E2%89%A53.9-3776ab.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A51.13-ee4c2c.svg)

<img src="assets/scan_graph.png" width="440" alt="SCAN: each basis function selects a few input variables through softmax component-selection weights; edge width is the weight">

</div>

---

SCAN (Scalable Component Additive Networks) is a **neural functional ANOVA model**: its prediction is a sum of
main effects and interactions

$$f(\mathbf{x}) = \beta_0 + \sum_j f_j(x_j) + \sum_{j \lt k} f_{jk}(x_j, x_k) + \sum_{j \lt k \lt l} f_{jkl}(x_j, x_k, x_l) + \cdots$$

SCAN learns which features each basis function combines, so components of different orders are selected and
estimated jointly, without specifying a maximum order or enumerating candidate interactions in advance.

- 🧩 **Interpretable**: the trained model is rewritten as a functional ANOVA model, and a post-hoc identification step gives uniquely defined components $`\hat f^{*}_S`$ that can be plotted. It only needs the subsets of the discovered feature sets, not all subsets of the $`p`$ inputs.
- 🔍 **Data-adaptive component selection**: main effects, pairwise and higher-order interactions are chosen by the data through sparse component-selection weights.
- ⚡ **Scalable**: standard mini-batch training. In the paper, the training time per epoch grows only from 0.25 s to 0.45 s as $`p`$ goes from 10 to 300, while exhaustive second-order models run out of memory or take up to an hour per epoch; SCAN is also applied to 12,502 gene-expression inputs.
- 🌡️ **Local and global temperatures**: a local temperature $`\mathbb{T}`$ controls how concentrated the selection is within each basis function, and a global component-selection parameter $`\mathbf{g}`$ with temperature $`\mathbb{T}_g`$, shared by all basis functions, removes irrelevant features from the whole model. Both temperatures are annealed during training.
- 📐 **Theory**: universal approximation, a minimax optimal convergence rate up to a logarithmic factor, and component selection consistency.
- 🤝 **Package extra (not part of the paper)**: several trained SCANs can be merged into a single SCAN (`SCAN.merge`), so ensembles stay interpretable.

## How it works

SCAN is a weighted sum of $`T`$ basis functions,

$$f_{\text{SCAN}}(\mathbf{x}) = \sum_{t=1}^{T} w_t\, \mathcal{M}_t(\mathbf{x}), \qquad \mathcal{M}_t(\mathbf{x}) = h\Big(\sum_{j=1}^{p} \alpha_{j,t}\, \mathcal{B}_{j,t}(x_j)\Big),$$

where $`h`$ is the sigmoid function and $`\mathcal{B}_{j,t}`$ is a univariate unit function, a depth-1 smooth decision tree
$`\mathcal{B}_{j,t}(x_j) = \beta_{j,t,1}\big(1 - \sigma((x_j - b_{j,t})/\gamma_{j,t})\big) + \beta_{j,t,2}\,\sigma((x_j - b_{j,t})/\gamma_{j,t})`$.
The component-selection weights are

$$(\alpha_{1,t}, \ldots, \alpha_{p,t})^\top = \text{softmax}\Big(\frac{\boldsymbol{\Theta}_t}{\mathbb{T}} + \frac{\mathbf{g}}{\mathbb{T}_g}\Big),$$

with a learnable $`\boldsymbol{\Theta}_t`$ for each basis function and a global component-selection parameter $`\mathbf{g}`$
shared by all of them. Both temperatures are annealed exponentially from $`\mathbb{T}_0 = \mathbb{T}_{g,0} = 3`$ to their
final values during the first ~60% of the epochs, so each basis function first explores all features and then
concentrates on a few.

After training, negligible weights are truncated ($`\alpha_{j,t} \le \epsilon_\alpha`$, with $`\epsilon_\alpha = 0.01`$), so that
$`\mathcal{M}_t`$ depends only on $`S_t = \{j : \alpha_{j,t} \gt \epsilon_\alpha\}`$. Basis functions with the same feature set form one
component, and the post-hoc identification $`\hat f^{*}_S = \Pi_S \hat f_{\text{SCAN}}`$ (an inclusion-exclusion projection over
the empirical marginals, computed on the subsets of the discovered sets $`S_t`$) makes the components unique.
The importance of a component is its empirical norm $`\|\hat f^{*}_S\|_{2,n}`$.

<sub>Implementation notes: in the code, $`h_t(z) = \sigma(z/\tau_t)`$ has a learnable scale $`\tau_t`$ for each basis function, the
truncation threshold $`\epsilon_\alpha`$ is the `threshold` argument, and `purified_components` approximates the integrals by
averaging over background rows (the paper uses 100 empirical quantiles of each feature).</sub>

<p align="center">
  <img src="assets/architecture_full.png" width="720" alt="SCAN architecture: basis functions with softmax component-selection weights, a sigmoid, and the weighted sum of the basis functions">
</p>

<p align="center">
  <img src="assets/annealing.png" width="820" alt="During training the temperature decreases, the effective order of the basis functions drops and the validation error stays low">
  <br><sub>From the example notebook (synthetic $`f^{(2)}`$, 50 inputs, local temperature only): as the temperature decreases, the effective order of the basis functions falls from about 50 to 2 while the validation error stays flat.</sub>
</p>

## Installation

```bash
git clone https://github.com/ParkSeokhun/SCAN.git
cd SCAN
pip install -e .            # or: pip install -e ".[examples]" for the notebooks
```

Requirements: Python ≥ 3.9, PyTorch ≥ 1.13, NumPy, scikit-learn (and matplotlib for the examples). A GPU is optional.

## Quick start

Run the bundled example on the CPU. It fits the synthetic function $`f^{(2)}`$ of the paper
(50 inputs, 40 of which are pure noise) with a small setting. The output below is an illustration, not a result of
the paper (see [Results](#results)):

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

# x_*: inputs [n, p] (standardised; the paper's benchmarks min-max scale them); y_*: responses [n]
model = train_scan(x_train, y_train, x_val, y_val, task="regression", num_trees=200,   # T basis functions
                   temperature=(3.0, 0.1),           # local temperature: 3 -> 0.1
                   global_temperature=(3.0, 0.03),   # global temperature T_g: 3 -> 0.03 (None: no global parameter g)
                   epochs=500, lr=1e-2, weight_decay=1e-3, device="cuda")
print("test RMSE", evaluate(model, x_test, y_test))

# identified functional ANOVA components up to order 3, evaluated on test inputs
comps = purified_components(model, x_test[:500], x_train[:300], threshold=0.01, max_order=3)  # threshold = eps_alpha
for S, norm in component_importance(comps)[:10]:
    print(S, norm)                                   # S: tuple of 0-indexed variables, norm: ||f_S||_{2,n}

# package extra (not in the paper): an ensemble of SCANs is again a SCAN
ensemble = SCAN.merge([model_a, model_b, model_c])
```

## Results

The tables below are taken from the paper (means; standard deviations are given in the paper).

**Prediction on nine benchmark datasets** (paper, Table II).
RMSE for regression (lower is better), AUROC for classification (higher is better). Bold: best among the
functional ANOVA models. NAM, NBM, ANOVA-TPNN and NODE-GAM use components up to order 1 or 2.

| Model | Calhousing | Wine | Microsoft | Yahoo | Churn | Letter | Credit | Drybean | Madelon |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| NAM | 0.525 | 0.720 | 0.774 | 0.797 | 0.846 | 0.986 | 0.980 | 0.996 | 0.644 |
| NBM | 0.502 | 0.702 | 0.770 | 0.783 | 0.845 | 0.990 | **0.985** | 0.995 | 0.670 |
| ANOVA-TPNN | 0.512 | 0.704 | 0.756 | 0.787 | 0.842 | 0.984 | 0.984 | **0.998** | 0.587 |
| NODE-GAM | 0.515 | 0.723 | 0.756 | 0.777 | 0.830 | 0.988 | **0.985** | 0.996 | 0.792 |
| EBM | 0.473 | **0.663** | 0.759 | 0.775 | 0.846 | 0.988 | 0.979 | 0.996 | 0.818 |
| **SCAN** | **0.471** | 0.690 | **0.744** | **0.763** | **0.848** | **0.995** | 0.983 | 0.997 | **0.895** |
| *XGB (black box)* | 0.452 | 0.635 | 0.712 | 0.731 | 0.846 | 0.997 | 0.983 | 0.997 | 0.894 |
| *MLP (black box)* | 0.518 | 0.696 | 0.741 | 0.768 | 0.842 | 0.980 | 0.980 | 0.997 | 0.605 |
| *KAN (black box)* | 0.505 | 0.725 | 0.750 | 0.765 | 0.847 | 0.996 | 0.982 | 0.997 | 0.616 |

**Component selection on synthetic data** (paper, Table V). $`Y = f^{(k)}(\mathbf{x}) + \epsilon`$ with $`p = 50`$ inputs
(10 informative, 40 noise) and signal-to-noise ratio 5. For each order, the AUROC measures how well the component
importances $`\|\hat f_S\|_{2,n}`$ separate the true components from the others. The baselines are limited to
components up to order 2 (—).

| Model | $`f^{(1)}`$ order 1 | 2 | 3 | $`f^{(2)}`$ order 1 | 2 | 3 | $`f^{(3)}`$ order 1 | 2 | 3 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| NAM | 0.528 | 0.508 | — | 0.417 | 0.838 | — | 0.522 | 0.542 | — |
| NBM | 0.737 | 0.739 | — | 0.660 | 0.950 | — | 0.708 | 0.726 | — |
| ANOVA-TPNN | 0.949 | 0.893 | — | 0.808 | 0.946 | — | 0.763 | 0.558 | — |
| NODE-GAM | 0.954 | 0.805 | — | 0.857 | 0.950 | — | 0.851 | 0.702 | — |
| EBM | 0.930 | 0.805 | — | 0.848 | 0.950 | — | 0.862 | 0.796 | — |
| **SCAN** | **0.983** | **0.927** | **0.937** | **0.956** | **0.999** | **1.000** | **0.971** | **0.860** | **0.810** |

Other results in the paper:

- **Training cost** (Table III, $`n = 10{,}000`$, $`T = 200`$): as $`p`$ grows from 10 to 300, SCAN needs 0.25–0.45 s per epoch and
  0.03–0.11 GB of GPU memory. NB²M runs out of memory (24 GB) for $`p \ge 200`$, NA²M for $`p = 300`$, and ANOVA-T²PNN takes
  about one hour per epoch at $`p = 300`$.
- **Global component-selection parameter** (Table IV, Madelon AUROC): fixed $`\mathbb{T}`$ 0.656, annealing $`\mathbb{T}`$ 0.785,
  $`\mathbf{g}`$ with annealing of $`\mathbb{T}`$ and $`\mathbb{T}_g`$ 0.895.
- **Breast cancer gene expression** (Table VI, $`p = 12{,}502`$ genes, pCR prediction on the external cohort): AUROC 0.726 for
  SCAN, 0.714 for EBM, 0.654 for NODE-GAM; NAM, NBM and ANOVA-TPNN could not be run. SCAN selects 61 components
  on 53 genes (53 main effects, seven second-order and one third-order component).

### Example notebooks (not the paper experiments)

The notebooks are short illustrations of the package with their own settings; their numbers are not comparable with
the tables above.

**Synthetic function $`f^{(2)}`$ with 50 inputs** ([`examples/synthetic_example.ipynb`](examples/synthetic_example.ipynb)). The true function has components of order 1 to 4 (e.g. $`x_1x_2`$, $`2^{x_3+x_5+x_6}`$, $`2^{x_3+x_4+x_5+x_7}`$).
An ensemble of several models merged with `SCAN.merge` reaches test RMSE 0.935 (noise level 0.897) and component-selection
AUROC 0.985 / 1.000 / 1.000 for orders 1 / 2 / 3.

<p align="center"><img src="assets/synthetic_components.png" width="820" alt="Estimated main effect of x10 and the x1-x2 interaction against the truth"></p>

**California housing** ([`examples/california_housing.ipynb`](examples/california_housing.ipynb)). Test RMSE 0.504 (in units of 100,000 USD), against 1.040 for linear regression and 0.465 for
scikit-learn's `HistGradientBoostingRegressor`, while every prediction is a readable sum of main effects and a few
interactions.

<p align="center"><img src="assets/california_main_effects.png" width="900" alt="Main effects of longitude, latitude, median income and average occupancy on house value"></p>

<p align="center">
  <img src="assets/california_lat_long.png" width="420" alt="Latitude x longitude interaction on a grid with the districts overlaid">
  <br><sub>The latitude × longitude interaction, with the districts overlaid: location effects beyond the two main effects.</sub>
</p>

## Examples

| file | content |
|---|---|
| [`examples/quickstart.py`](examples/quickstart.py) | short CPU script: fit the synthetic function f⁽²⁾ (50 inputs), list the recovered components, component-selection AUROC, main-effect plot |
| [`examples/synthetic_example.ipynb`](examples/synthetic_example.ipynb) | synthetic function with known components: training with temperature annealing, ensemble (`SCAN.merge`), component identification, component-selection AUROC by order, estimated vs. true components |
| [`examples/california_housing.ipynb`](examples/california_housing.ipynb) | real data: local and global temperature annealing, comparison with linear regression and gradient boosting, main effects, latitude × longitude interaction |

## Package contents

| File | Contents |
|---|---|
| `scan/model.py` | `SCAN` module (memory-efficient fused forward/backward for large `p`, `SCAN.merge` for ensembles) |
| `scan/train.py` | `train_scan` (annealing of the local and global temperatures, best-validation-epoch selection), `predict`, `evaluate` |
| `scan/anova.py` | `purified_components` (truncation and post-hoc identification of the functional ANOVA components of a fitted SCAN), `component_importance` |
| `scan/synthetic.py` | synthetic functions f⁽¹⁾, f⁽²⁾, f⁽³⁾ of the paper, their true components and the component-selection AUROC |

## Main options of `train_scan`

| Argument | Meaning |
|---|---|
| `task` | `"regression"` (MSE), `"binary"` (logistic loss, validation AUROC), `"multiclass"` (cross entropy, validation accuracy) |
| `num_trees` | number of basis functions `T` (paper grid: 100, 200, 500, 1000) |
| `temperature` | `(T_0, T_end)` of the local temperature, or a float for a fixed temperature (paper: `T_0 = 3`, `T_end` in {0.03, 0.1, 0.3}) |
| `global_temperature` | `(T_g0, T_g_end)` of the temperature of the global component-selection parameter `g`, a float for a fixed `T_g`, or `None` for SCAN without `g` (paper: `T_g0 = 3`, `T_g_end` in {0.01, 0.02, 0.03}, `T_g_end < T_end`) |
| `anneal_frac`, `schedule` | fraction of epochs over which the temperatures are annealed (default 0.6, as in the paper), `"geometric"` (the paper's exponential schedule) / `"linear"` / `"cosine"` |
| `fused`, `chunk_size` | memory-efficient computation of the basis functions; set `chunk_size` (e.g. 1024) when `p` is in the thousands |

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
