# SCAN: Scalable Component Additive Network

PyTorch implementation of SCAN, an interpretable neural network whose prediction decomposes into functional ANOVA
components of arbitrary order.

SCAN is a sum of modules,

```
f(x) = sum_t  w_t * h_t( sum_j alpha_{j,t} * B_{j,t}(x_j) ),
alpha_{.,t} = softmax(Theta_t / T + g / T_g),
```

where `B_{j,t}` is a depth-1 smooth tree and `h_t(z) = sigmoid(z / tau_t)`. The selection weights `alpha` choose the
variables of each module:

- **Module temperature `T`** controls the order of each module (how many variables it uses).
- **Global temperature `T_g`** of the shared feature prior `g` controls how many variables the whole model uses.

Both temperatures are annealed during training (dual temperature annealing). After training, the purified
functional ANOVA components `f_S` of the fitted model are computed exactly from its modules.

## Installation

```bash
git clone https://github.com/ParkSeokhun/SCAN.git
cd SCAN
pip install -e .
```

Requirements: Python ≥ 3.9, PyTorch ≥ 1.13, NumPy, scikit-learn (and matplotlib for the example notebook).

## Quick start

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

## Examples

| notebook | content |
|---|---|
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

## Citation

Citation information will be added when the paper is available.
