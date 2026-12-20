import copy

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .model import SCAN


def scheduled_value(start, end, u, schedule="geometric"):
    """Value at progress u in [0, 1] of a schedule from `start` to `end`."""
    if schedule == "geometric":
        return start * (end / start) ** u
    if schedule == "linear":
        return start + (end - start) * u
    if schedule == "cosine":
        return float(np.exp(np.log(end) + 0.5 * (np.log(start) - np.log(end)) * (1 + np.cos(np.pi * u))))
    raise ValueError(schedule)


def train_scan(x_train, y_train, x_val, y_val, task="regression", num_trees=200,
               temperature=(3.0, 0.1), global_temperature=(3.0, 0.03), anneal_frac=0.6, schedule="geometric",
               lr=1e-2, weight_decay=1e-3, epochs=500, batch_size=1024, patience=None, output_l1=0.01,
               fused=True, chunk_size=None, device="cpu", seed=0, verbose=100, history=None):
    """
    Trains SCAN with (dual) temperature annealing and returns the model of the best validation epoch.

    x_*: float arrays / tensors [n, p] (standardise them beforehand); y_*: [n] or [n, 1].
    task: "regression" (MSE), "binary" (logistic loss, y in {0, 1}) or "multiclass" (cross entropy, y in {0..K-1}).
    temperature: (T_0, T_end) of the module temperature T, or a single float for a fixed T.
    global_temperature: (T_g0, T_g_end) of the global temperature of the feature prior g, a float for a fixed T_g,
        or None for SCAN without the feature prior (alpha = softmax(Theta / T)).
    Both temperatures move from start to end over the first `anneal_frac` of the epochs (geometric by default) and
    stay at the end value afterwards.
    The loss is summed over the batch; weight_decay is the L2 penalty of Adam on all parameters; for regression
    output_l1 * sum |f(x)| is added as in the paper.
    Validation measure: RMSE (regression, on the scale of y_val) or AUROC (binary) / accuracy (multiclass).
    history: optional list; one dict per epoch (T, T_g, effective order, #used features, train loss, val) is appended.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_train, x_val = tensor(x_train).to(device), tensor(x_val).to(device)
    y_train, y_val = tensor(y_train).reshape(len(x_train), -1).to(device), tensor(y_val).reshape(len(x_val), -1)
    n, p = x_train.shape
    out_dim = int(y_train.max().item()) + 1 if task == "multiclass" else 1
    T0, T1 = temperature if isinstance(temperature, (tuple, list)) else (temperature, temperature)
    feature_prior = global_temperature is not None
    Tg0, Tg1 = (global_temperature if isinstance(global_temperature, (tuple, list))
                else (global_temperature, global_temperature)) if feature_prior else (1.0, 1.0)

    model = SCAN(p, num_trees, out_dim, temperature=T0, feature_prior=feature_prior, global_temperature=Tg0,
                 fused=fused, chunk_size=chunk_size).to(device)
    model.initialize(x_train[torch.randperm(n, device=device)[:max(batch_size, 1000)]])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.95, 0.998))
    if task == "regression":
        loss_fn = lambda out, y: ((out - y) ** 2).sum() + output_l1 * out.abs().sum()
    elif task == "binary":
        loss_fn = lambda out, y: torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction="sum")
    else:
        loss_fn = lambda out, y: torch.nn.functional.cross_entropy(out, y[:, 0].long(), reduction="sum")

    anneal_epochs = max(1, int(anneal_frac * epochs))
    better = (lambda a, b: a <= b) if task == "regression" else (lambda a, b: a >= b)
    best, best_state, best_epoch = None, None, 0
    for epoch in range(epochs):
        u = min(1.0, epoch / anneal_epochs)
        model.set_temperature(scheduled_value(T0, T1, u, schedule))
        if feature_prior:
            model.set_global_temperature(scheduled_value(Tg0, Tg1, u, schedule))

        model.train()
        loss_sum = 0.0
        for idx in torch.randperm(n, device=device).split(batch_size):
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()

        val = evaluate(model, x_val, y_val, task)
        if history is not None:
            history.append(dict(epoch=epoch, T=float(model.temperature),
                                T_g=float(model.global_temperature) if feature_prior else None,
                                effective_order=model.effective_order(), used_features=model.num_used_features(),
                                train_loss=loss_sum / n, val=val))
        if best is None or better(val, best):
            best, best_state, best_epoch = val, copy.deepcopy(model.state_dict()), epoch
        if verbose and (epoch % verbose == 0 or epoch == epochs - 1):
            print(f"epoch {epoch:4d} | T {float(model.temperature):.3g}"
                  + (f" | T_g {float(model.global_temperature):.3g}" if feature_prior else "")
                  + f" | eff. order {model.effective_order():.2f} | used features {model.num_used_features()}"
                  + f" | train loss {loss_sum / n:.4f} | val {val:.4f} | best {best:.4f} (epoch {best_epoch})")
        if patience is not None and epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    return model.eval()


def tensor(a):
    return torch.as_tensor(a if torch.is_tensor(a) else np.asarray(a), dtype=torch.float32)


@torch.no_grad()
def predict(model, x, batch_size=4096):
    """Model output [n, out_dim] (logits for classification)."""
    device = model.theta.device
    x = tensor(x)
    return torch.cat([model(x[i:i + batch_size].to(device)).cpu() for i in range(0, len(x), batch_size)])


def evaluate(model, x, y, task="regression"):
    """RMSE (regression), AUROC (binary) or accuracy (multiclass)."""
    out = predict(model, x)
    y = tensor(y).cpu().reshape(len(out), -1)
    if task == "regression":
        return torch.sqrt(((out - y) ** 2).mean()).item()
    if task == "binary":
        return float(roc_auc_score(y[:, 0].numpy(), out[:, 0].numpy()))
    return (out.argmax(1) == y[:, 0].long()).float().mean().item()
