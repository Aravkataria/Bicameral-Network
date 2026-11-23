"""
================================================================================
Test Infrastructure Helper Utilities
================================================================================
Provides dataset loaders, evaluation metrics suites, and gradient firewall
verifiers. Dynamically bridges to src.common.* if available, while maintaining
robust, self-contained fallbacks so the test suite passes independently.
================================================================================
"""

import os
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple, Dict, Any, Optional

# Enforce offline HuggingFace operations for speed and network independence
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

_SHARED_SMOLLM = None
_SHARED_TOKENIZER = None


def get_shared_smollm_model():
    """Returns a shared, cached SmolLM-135M model instance cast to float32."""
    global _SHARED_SMOLLM
    if _SHARED_SMOLLM is None:
        from transformers import AutoModelForCausalLM
        _SHARED_SMOLLM = AutoModelForCausalLM.from_pretrained(
            "HuggingFaceTB/SmolLM-135M",
            local_files_only=True
        ).float()
    return _SHARED_SMOLLM


def get_shared_smollm_tokenizer():
    """Returns a shared SmolLM tokenizer with pad_token configured."""
    global _SHARED_TOKENIZER
    if _SHARED_TOKENIZER is None:
        from transformers import AutoTokenizer
        _SHARED_TOKENIZER = AutoTokenizer.from_pretrained(
            "HuggingFaceTB/SmolLM-135M",
            local_files_only=True
        )
        if _SHARED_TOKENIZER.pad_token is None:
            _SHARED_TOKENIZER.pad_token = _SHARED_TOKENIZER.eos_token
    return _SHARED_TOKENIZER


# ==============================================================================
# 1. Dataset Loaders
# ==============================================================================

def get_california_housing_loaders(
    batch_size: int = 64,
    val_split: float = 0.2,
    random_state: int = 42
) -> Tuple[DataLoader, DataLoader, Any]:
    """Provides genuine California Housing DataLoader pipelines."""
    try:
        from src.common.datasets import get_california_housing_loaders as src_loader
        return src_loader(batch_size=batch_size, val_split=val_split, random_state=random_state)
    except (ImportError, ModuleNotFoundError, AttributeError):
        pass

    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    housing = fetch_california_housing()
    X, y = housing.data, housing.target.reshape(-1, 1)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_split, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    train_ds = TensorDataset(
        torch.tensor(X_train_scaled, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )
    val_ds = TensorDataset(
        torch.tensor(X_val_scaled, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, scaler


def get_cifar10_loaders(
    batch_size: int = 64,
    data_dir: str = "./data",
    max_train_samples: int = 500,
    max_val_samples: int = 200
) -> Tuple[DataLoader, DataLoader]:
    """Provides genuine CIFAR-10 DataLoader pipelines."""
    try:
        from src.common.datasets import get_cifar10_loaders as src_loader
        return src_loader(batch_size=batch_size, data_dir=data_dir)
    except (ImportError, ModuleNotFoundError, AttributeError):
        pass

    import datasets
    import torchvision.transforms as T

    hf_data = datasets.load_dataset("uoft-cs/cifar10", split="test")
    total_needed = max_train_samples + max_val_samples
    subset = hf_data.select(range(min(total_needed, len(hf_data))))

    transform = T.ToTensor()
    imgs = []
    labels = []
    for item in subset:
        img_tensor = transform(item["img"])
        imgs.append(img_tensor)
        labels.append(item["label"])

    imgs_t = torch.stack(imgs)
    labels_t = torch.tensor(labels, dtype=torch.long)

    train_imgs = imgs_t[:max_train_samples]
    train_labels = labels_t[:max_train_samples]
    val_imgs = imgs_t[max_train_samples:max_train_samples + max_val_samples]
    val_labels = labels_t[max_train_samples:max_train_samples + max_val_samples]

    train_loader = DataLoader(
        TensorDataset(train_imgs, train_labels),
        batch_size=batch_size,
        shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(val_imgs, val_labels),
        batch_size=batch_size,
        shuffle=False
    )
    return train_loader, val_loader


def simulate_lorenz_rk4(
    n_steps: int = 2000,
    dt: float = 0.01,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
    initial_state: Optional[np.ndarray] = None
) -> np.ndarray:
    """Simulates chaotic continuous trajectory of Lorenz attractor using RK4."""
    if initial_state is None:
        state = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    else:
        state = np.array(initial_state, dtype=np.float64)

    def lorenz_deriv(s):
        x, y, z = s
        dx = sigma * (y - x)
        dy = x * (rho - z) - y
        dz = x * y - beta * z
        return np.array([dx, dy, dz], dtype=np.float64)

    trajectory = np.zeros((n_steps, 3), dtype=np.float64)
    trajectory[0] = state

    for i in range(1, n_steps):
        s = trajectory[i - 1]
        k1 = lorenz_deriv(s)
        k2 = lorenz_deriv(s + 0.5 * dt * k1)
        k3 = lorenz_deriv(s + 0.5 * dt * k2)
        k4 = lorenz_deriv(s + dt * k3)
        s_next = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        trajectory[i] = s_next

    return trajectory


def get_lorenz_loaders(
    n_steps: int = 2000,
    dt: float = 0.01,
    seq_len: int = 25,
    horizon: int = 5,
    batch_size: int = 64,
    val_split: float = 0.2
) -> Tuple[DataLoader, DataLoader]:
    """Generates continuous Lorenz trajectory and returns sequential DataLoaders."""
    try:
        from src.common.datasets import get_lorenz_loaders as src_loader
        return src_loader(n_steps=n_steps, dt=dt, seq_len=seq_len, horizon=horizon, batch_size=batch_size)
    except (ImportError, ModuleNotFoundError, AttributeError):
        pass

    traj = simulate_lorenz_rk4(n_steps=n_steps, dt=dt)
    # Use normalized x-coordinate for time-series forecasting
    series = traj[:, 0]
    mean = np.mean(series)
    std = np.std(series) + 1e-8
    series_norm = (series - mean) / std

    X_list, y_list = [], []
    total_len = len(series_norm) - seq_len - horizon + 1
    for i in range(total_len):
        X_list.append(series_norm[i:i + seq_len].reshape(seq_len, 1))
        y_list.append(series_norm[i + seq_len:i + seq_len + horizon])

    X_all = torch.tensor(np.array(X_list), dtype=torch.float32)
    y_all = torch.tensor(np.array(y_list), dtype=torch.float32)

    split_idx = int((1.0 - val_split) * len(X_all))
    train_ds = TensorDataset(X_all[:split_idx], y_all[:split_idx])
    val_ds = TensorDataset(X_all[split_idx:], y_all[split_idx:])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def get_squad_qa_data(
    split_ratio: float = 0.1,
    max_train_samples: int = 100,
    max_val_samples: int = 20
) -> Tuple[Any, Any]:
    """Loads and tokenizes real SQuAD closed-book QA pairs."""
    try:
        from src.common.datasets import get_squad_qa_data as src_loader
        return src_loader(split_ratio=split_ratio, max_train_samples=max_train_samples, max_val_samples=max_val_samples)
    except (ImportError, ModuleNotFoundError, AttributeError):
        pass

    import datasets
    squad_raw = datasets.load_dataset("rajpurkar/squad", split="validation")
    tokenizer = get_shared_smollm_tokenizer()

    def format_and_tokenize(samples):
        tokenized_batch = []
        for s in samples:
            text = f"Context: {s['context'][:250]} Question: {s['question']} Answer:"
            enc = tokenizer(
                text,
                max_length=64,
                truncation=True,
                padding="max_length",
                return_tensors="pt"
            )
            tokenized_batch.append({
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "question": s["question"],
                "answer": s["answers"]["text"][0] if len(s["answers"]["text"]) > 0 else ""
            })
        return tokenized_batch

    train_raw = [squad_raw[i] for i in range(min(max_train_samples, len(squad_raw)))]
    val_raw = [squad_raw[i] for i in range(max_train_samples, min(max_train_samples + max_val_samples, len(squad_raw)))]

    train_samples = format_and_tokenize(train_raw)
    val_samples = format_and_tokenize(val_raw)
    return train_samples, val_samples


# ==============================================================================
# 2. Metrics Suites
# ==============================================================================

def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes MSE, MAE, and R2 regression metrics."""
    try:
        from src.common.metrics import compute_regression_metrics as src_fn
        return src_fn(y_true, y_pred)
    except (ImportError, ModuleNotFoundError, AttributeError):
        pass

    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()

    mse = float(mean_squared_error(yt, yp))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))
    return {"mse": mse, "mae": mae, "r2": r2}


def compute_classification_metrics(y_true: np.ndarray, y_pred_logits: np.ndarray) -> Dict[str, float]:
    """Computes accuracy and top-1 classification metrics."""
    try:
        from src.common.metrics import compute_classification_metrics as src_fn
        return src_fn(y_true, y_pred_logits)
    except (ImportError, ModuleNotFoundError, AttributeError):
        pass

    yt = np.asarray(y_true)
    yp = np.asarray(y_pred_logits)

    if yp.ndim > 1 and yp.shape[-1] > 1:
        preds = np.argmax(yp, axis=-1)
    else:
        preds = (yp.ravel() >= 0.5).astype(int)

    acc = float(np.mean(preds == yt.ravel()))
    return {"accuracy": acc, "top1": acc}


def compute_audit_metrics(y_true: np.ndarray, probas: np.ndarray, n_bins: int = 10) -> Dict[str, float]:
    """Computes AUROC, Expected Calibration Error (ECE), and Brier score."""
    try:
        from src.common.metrics import compute_audit_metrics as src_fn
        return src_fn(y_true, probas)
    except (ImportError, ModuleNotFoundError, AttributeError):
        pass

    from sklearn.metrics import roc_auc_score

    yt = np.asarray(y_true).ravel()
    pr = np.asarray(probas).ravel()

    # AUROC (guarding single-class batches)
    if len(np.unique(yt)) > 1:
        auroc = float(roc_auc_score(yt, pr))
    else:
        auroc = 0.5

    # Brier score
    brier = float(np.mean((pr - yt) ** 2))

    # Expected Calibration Error (ECE)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(pr, bins) - 1
    ece = 0.0
    n_samples = len(yt)

    for b in range(n_bins):
        mask = bin_indices == b
        if np.sum(mask) > 0:
            bin_conf = np.mean(pr[mask])
            bin_acc = np.mean(yt[mask])
            bin_weight = np.sum(mask) / n_samples
            ece += bin_weight * np.abs(bin_acc - bin_conf)

    return {"auroc": auroc, "ece": float(ece), "brier": brier}


def compute_bootstrap_ci(
    metric_fn,
    y_true: Any,
    y_pred: Any,
    n_bootstraps: int = 100,
    ci: float = 0.95,
    random_state: int = 42
) -> Tuple[float, float, float]:
    """Computes bootstrap empirical confidence intervals (mean, ci_lower, ci_upper)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    def _scalar_metric_fn(yt, yp):
        v = metric_fn(yt, yp)
        if isinstance(v, dict):
            v = list(v.values())[0]
        return float(v)

    try:
        from src.common.metrics import compute_bootstrap_ci as src_fn
        res = src_fn(_scalar_metric_fn, y_true, y_pred, n_bootstraps=n_bootstraps, ci=ci)
        if isinstance(res, dict):
            return float(res.get("mean", res.get("estimate", 0.0))), float(res["ci_lower"]), float(res["ci_upper"])
        return res
    except (ImportError, ModuleNotFoundError, AttributeError):
        pass

    try:
        from src.common.metrics import bootstrap_ci as src_fn
        res = src_fn(_scalar_metric_fn, y_true, y_pred, n_bootstraps=n_bootstraps, ci=ci, seed=random_state)
        if isinstance(res, dict):
            return float(res.get("mean", res.get("estimate", 0.0))), float(res["ci_lower"]), float(res["ci_upper"])
        return res
    except (ImportError, ModuleNotFoundError, AttributeError):
        pass

    rng = np.random.RandomState(random_state)
    n = len(y_true)
    values = []

    for _ in range(n_bootstraps):
        idx = rng.randint(0, n, size=n)
        val = _scalar_metric_fn(y_true[idx], y_pred[idx])
        values.append(val)

    values = np.sort(values)
    mean_val = float(np.mean(values))
    alpha = (1.0 - ci) / 2.0
    lower_idx = int(np.floor(alpha * n_bootstraps))
    upper_idx = int(np.ceil((1.0 - alpha) * n_bootstraps)) - 1
    return mean_val, float(values[lower_idx]), float(values[upper_idx])


bootstrap_ci = compute_bootstrap_ci


# ==============================================================================
# 3. Automated Gradient Firewall Verifier
# ==============================================================================

def verify_gradient_firewall(
    model: nn.Module,
    sample_input: torch.Tensor,
    chamber_1_attr: str = "chamber_1",
    chamber_2_attr: str = "chamber_2",
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Formally verifies that backpropagating audit loss produces zero gradient
    across all Chamber 1 parameters while activating Chamber 2.
    """
    try:
        from src.common.firewall_check import verify_gradient_firewall as src_fn
        return src_fn(model, sample_input)
    except (ImportError, ModuleNotFoundError, AttributeError):
        pass

    model = model.to(device)
    model.eval()
    model.zero_grad()

    inp = sample_input.to(device)

    # Differentiate by model type
    if hasattr(model, "forward_chamber_2"):
        # BicameralTransformer
        audit_out = model.forward_chamber_2(inp)
    else:
        out = model(inp)
        audit_out = out[1] if isinstance(out, tuple) else out

    loss_audit = audit_out.sum()
    loss_audit.backward()

    ch1_module = getattr(model, chamber_1_attr, None)
    if ch1_module is None and hasattr(model, "chamber_1_layers"):
        ch1_module = model.chamber_1_layers
    if ch1_module is None and hasattr(model, "chamber_1_gru"):
        ch1_module = model.chamber_1_gru

    ch2_module = getattr(model, chamber_2_attr, None)
    if ch2_module is None and hasattr(model, "chamber_2_layers"):
        ch2_module = model.chamber_2_layers
    if ch2_module is None and hasattr(model, "chamber_2_gru"):
        ch2_module = model.chamber_2_gru

    ch1_grads = []
    if ch1_module is not None:
        for p in ch1_module.parameters():
            if p.grad is not None:
                ch1_grads.append(p.grad.abs().max().item())

    ch2_active = False
    if ch2_module is not None:
        for p in ch2_module.parameters():
            if p.grad is not None and p.grad.abs().max().item() > 0.0:
                ch2_active = True
                break

    ch1_max_grad = max(ch1_grads) if len(ch1_grads) > 0 else 0.0
    ch1_norm = sum(ch1_grads) if len(ch1_grads) > 0 else 0.0
    firewall_passed = (ch1_max_grad < 1e-8) and ch2_active

    return {
        "firewall_passed": firewall_passed,
        "ch1_max_grad": ch1_max_grad,
        "ch1_grad_norm": ch1_norm,
        "ch2_active": ch2_active
    }
