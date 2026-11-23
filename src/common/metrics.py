"""
================================================================================
Common Statistical & Deep Learning Metrics Suite for Bicameral Networks
================================================================================
Provides robust calculation of regression, classification, calibration,
and bootstrap confidence intervals across all 4 canonical deep learning pillars.
================================================================================
"""

from typing import Any, Callable, Dict, Optional, Tuple, Union
import numpy as np
from sklearn.metrics import roc_auc_score

ArrayLike = Union[np.ndarray, list, Tuple, Any]


def _to_numpy(x: ArrayLike) -> np.ndarray:
    """Safely converts input array-like or torch.Tensor to a flat numpy array."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def compute_regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> Dict[str, float]:
    """
    Computes continuous regression metrics: MSE, RMSE, MAE, and R2.
    
    Includes robust edge-case handling for constant target values (zero variance),
    preventing ZeroDivisionError and NaN.
    """
    yt = _to_numpy(y_true).astype(np.float64).ravel()
    yp = _to_numpy(y_pred).astype(np.float64).ravel()

    if len(yt) == 0:
        return {"mse": float("nan"), "rmse": float("nan"), "mae": float("nan"), "r2": float("nan")}
    if len(yt) != len(yp):
        raise ValueError(f"Shape mismatch: len(y_true)={len(yt)} != len(y_pred)={len(yp)}")

    mse = float(np.mean((yt - yp) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(yt - yp)))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    ss_res = float(np.sum((yt - yp) ** 2))

    if ss_tot == 0.0:
        # Standard scikit-learn convention: if both residuals and variance are zero, perfect fit
        r2 = 1.0 if ss_res == 0.0 else 0.0
    else:
        r2 = float(1.0 - (ss_res / ss_tot))

    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


def compute_auroc(y_true: ArrayLike, y_scores: ArrayLike, fallback: float = 0.5) -> float:
    """
    Computes Area Under ROC Curve with robust tie resolution and single-class handling.
    
    If the batch contains only a single class (e.g. all 0s or all 1s), returns fallback
    gracefully without raising an unhandled exception.
    """
    yt = _to_numpy(y_true).ravel()
    ys = _to_numpy(y_scores).ravel()

    if len(yt) == 0 or len(np.unique(yt)) < 2:
        return float(fallback)

    try:
        val = roc_auc_score(yt, ys)
        return float(fallback) if np.isnan(val) else float(val)
    except Exception:
        return float(fallback)


def compute_ece(
    y_true: ArrayLike,
    y_scores: ArrayLike,
    n_bins: int = 10,
    strategy: str = "equal_width",
) -> float:
    """
    Computes Expected Calibration Error over M bins with boundary protection.

    Crucially, the final bin [bin_limits[-2], 1.0] is right-inclusive so that
    predictions with confidence exactly equal to 1.0 are properly counted.
    """
    yt = _to_numpy(y_true).ravel()
    ys = np.clip(_to_numpy(y_scores).astype(np.float64).ravel(), 0.0, 1.0)
    n = len(yt)
    if n == 0:
        return 0.0

    if strategy == "equal_width":
        bin_limits = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "equal_frequency":
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bin_limits = np.unique(np.percentile(ys, quantiles * 100))
        if len(bin_limits) <= 1:
            return float(np.abs(np.mean(ys) - np.mean(yt)))
    else:
        raise ValueError(f"Unknown binning strategy: {strategy}. Choose 'equal_width' or 'equal_frequency'.")

    ece = 0.0
    num_bins = len(bin_limits) - 1
    for i in range(num_bins):
        low, high = bin_limits[i], bin_limits[i + 1]
        # Include upper boundary on the final bin
        if i == num_bins - 1:
            in_bin = (ys >= low) & (ys <= high)
        else:
            in_bin = (ys >= low) & (ys < high)

        count = int(np.sum(in_bin))
        if count > 0:
            bin_acc = float(np.mean(yt[in_bin]))
            bin_conf = float(np.mean(ys[in_bin]))
            ece += (count / n) * abs(bin_conf - bin_acc)

    return float(ece)


def compute_brier_score(y_true: ArrayLike, y_scores: ArrayLike) -> float:
    """
    Computes Brier Score: (1 / N) * sum((y_score_i - y_true_i)^2).
    """
    yt = _to_numpy(y_true).astype(np.float64).ravel()
    ys = np.clip(_to_numpy(y_scores).astype(np.float64).ravel(), 0.0, 1.0)
    if len(yt) == 0:
        return 0.0
    return float(np.mean((ys - yt) ** 2))


def compute_audit_metrics(y_true: ArrayLike, probas: ArrayLike) -> Dict[str, float]:
    """
    Computes composite auditing diagnostic metrics: AUROC, ECE, and Brier score.
    """
    return {
        "auroc": compute_auroc(y_true, probas),
        "ece": compute_ece(y_true, probas),
        "brier": compute_brier_score(y_true, probas),
    }


def compute_classification_metrics(y_true: ArrayLike, y_pred_logits: ArrayLike) -> Dict[str, float]:
    """
    Computes classification accuracy and top-1 hit rate.
    Supports both 2D multi-class logits (argmax) and 1D binary probabilities/logits.
    """
    yt = _to_numpy(y_true).ravel()
    logits = _to_numpy(y_pred_logits)

    if logits.ndim > 1 and logits.shape[1] > 1:
        yp = np.argmax(logits, axis=-1)
    else:
        # 1D probability or binary logit: threshold at 0.5 (or 0.0 if raw logit)
        yp_raw = logits.ravel()
        if (yp_raw < 0.0).any() or (yp_raw > 1.0).any():
            # Looks like unbounded logits -> apply sigmoid before thresholding at 0.5
            yp_prob = 1.0 / (1.0 + np.exp(-np.clip(yp_raw, -50.0, 50.0)))
            yp = (yp_prob >= 0.5).astype(int)
        else:
            yp = (yp_raw >= 0.5).astype(int)

    acc = float(np.mean(yp == yt)) if len(yt) > 0 else 0.0
    return {"accuracy": acc, "top1": acc}


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: ArrayLike,
    y_pred: ArrayLike,
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Computes empirical bootstrap confidence intervals (percentile method) for any metric.

    Args:
        metric_fn: Callable taking (y_true_resample, y_pred_resample) -> float.
        y_true: Ground truth targets.
        y_pred: Predicted values or probabilities.
        n_bootstraps: Number of bootstrap iterations (default 1000).
        ci: Confidence interval coverage (default 0.95 for 95% CI).
        seed: Random seed for reproducibility.

    Returns:
        Dict containing: 'estimate', 'mean', 'ci_lower', 'ci_upper', 'std'.
    """
    yt = _to_numpy(y_true)
    yp = _to_numpy(y_pred)
    n = len(yt)

    try:
        point_est = float(metric_fn(yt, yp))
    except Exception:
        point_est = 0.0

    if n < 2:
        return {
            "estimate": point_est,
            "mean": point_est,
            "ci_lower": point_est,
            "ci_upper": point_est,
            "std": 0.0,
        }

    rng = np.random.default_rng(seed)
    boot_stats = []
    alpha = (1.0 - ci) / 2.0

    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        try:
            val = metric_fn(yt[idx], yp[idx])
            if not np.isnan(val):
                boot_stats.append(float(val))
        except Exception:
            continue

    if not boot_stats:
        return {
            "estimate": point_est,
            "mean": point_est,
            "ci_lower": point_est,
            "ci_upper": point_est,
            "std": 0.0,
        }

    boot_arr = np.array(boot_stats)
    return {
        "estimate": point_est,
        "mean": float(np.mean(boot_arr)),
        "ci_lower": float(np.percentile(boot_arr, alpha * 100.0)),
        "ci_upper": float(np.percentile(boot_arr, (1.0 - alpha) * 100.0)),
        "std": float(np.std(boot_arr)),
    }
