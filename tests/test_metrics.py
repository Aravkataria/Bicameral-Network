"""
Unit tests for Shared Metrics Suite (src/common/metrics.py).
"""

import numpy as np
import pytest
import torch
from src.common.metrics import (
    compute_regression_metrics,
    compute_auroc,
    compute_ece,
    compute_brier_score,
    compute_audit_metrics,
    compute_classification_metrics,
    bootstrap_ci,
)


def test_regression_metrics_basic():
    """Tests MSE, RMSE, MAE, R2 against analytical ground truth."""
    y_true = [1.0, 2.0, 3.0, 4.0, 5.0]
    y_pred = [1.0, 2.0, 3.0, 4.0, 5.0]
    res = compute_regression_metrics(y_true, y_pred)
    assert res["mse"] == 0.0
    assert res["rmse"] == 0.0
    assert res["mae"] == 0.0
    assert res["r2"] == 1.0

    y_shift = [2.0, 3.0, 4.0, 5.0, 6.0]
    res_shift = compute_regression_metrics(y_true, y_shift)
    assert res_shift["mse"] == 1.0
    assert res_shift["rmse"] == 1.0
    assert res_shift["mae"] == 1.0
    assert res_shift["r2"] == 0.5


def test_regression_metrics_constant_target_edge_case():
    """
    Edge Case 8: When target variance SS_tot == 0.0,
    if residuals SS_res == 0.0 -> R2 = 1.0
    if residuals SS_res > 0.0 -> R2 = 0.0
    """
    res_perf = compute_regression_metrics([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    assert res_perf["r2"] == 1.0

    res_imparf = compute_regression_metrics([5.0, 5.0, 5.0], [5.0, 4.0, 5.0])
    assert res_imparf["r2"] == 0.0


def test_regression_metrics_tensor_and_shape_handling():
    """Verifies that torch.Tensors, 2D column vectors (N, 1), and lists are handled seamlessly."""
    yt_t = torch.tensor([[1.0], [2.0], [3.0]])
    yp_t = torch.tensor([[1.0], [2.5], [3.0]])
    res = compute_regression_metrics(yt_t, yp_t)
    assert pytest.approx(res["mse"], 1e-4) == 0.08333333

    with pytest.raises(ValueError):
        compute_regression_metrics([1, 2], [1, 2, 3])


def test_auroc_metric():
    """Tests AUROC under normal, inverted, tied, and single-class conditions."""
    # Perfect separation
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert compute_auroc(y_true, y_scores) == 1.0

    # Inverted separation
    assert compute_auroc(y_true, 1.0 - y_scores) == 0.0

    # Edge Case 10: Single-class batch returns fallback (0.5)
    single_class = np.array([0, 0, 0, 0])
    assert compute_auroc(single_class, y_scores, fallback=0.5) == 0.5

    # Empty array
    assert compute_auroc([], []) == 0.5


def test_ece_boundary_condition():
    """
    Edge Case 12: Samples with probability exactly 1.0 must be included in the last bin.
    """
    y_true = np.array([1, 0])
    y_scores = np.array([1.0, 0.0])
    ece_val = compute_ece(y_true, y_scores, n_bins=10)
    assert ece_val == 0.0

    # Test equal frequency strategy
    ece_eq_freq = compute_ece(y_true, y_scores, n_bins=2, strategy="equal_frequency")
    assert ece_eq_freq == 0.0

    # Test identical predictions
    ece_const = compute_ece([1, 0], [0.5, 0.5], strategy="equal_frequency")
    assert ece_const == 0.0


def test_brier_score():
    """Tests Brier calibration score calculation."""
    # Perfect calibration
    assert compute_brier_score([1, 0], [1.0, 0.0]) == 0.0
    # Complete miscalibration
    assert compute_brier_score([1, 0], [0.0, 1.0]) == 1.0
    # 50/50 uncertainty
    assert compute_brier_score([1, 0], [0.5, 0.5]) == 0.25


def test_audit_metrics_bundle():
    """Verifies composite compute_audit_metrics bundle."""
    bundle = compute_audit_metrics([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2])
    assert "auroc" in bundle
    assert "ece" in bundle
    assert "brier" in bundle
    assert bundle["auroc"] == 1.0
    assert bundle["ece"] <= 0.2


def test_classification_metrics():
    """Tests multi-class logits and 1D binary thresholding."""
    # Multi-class
    y_true_mc = np.array([0, 1, 2])
    logits_mc = np.array([
        [5.0, 1.0, 0.0],
        [0.0, 4.0, 1.0],
        [1.0, 2.0, 6.0],
    ])
    res_mc = compute_classification_metrics(y_true_mc, logits_mc)
    assert res_mc["accuracy"] == 1.0
    assert res_mc["top1"] == 1.0

    # Binary 1D
    y_true_bin = np.array([1, 0, 1])
    probs_bin = np.array([0.9, 0.1, 0.7])
    res_bin = compute_classification_metrics(y_true_bin, probs_bin)
    assert res_bin["accuracy"] == 1.0


def test_bootstrap_ci():
    """Verifies empirical bootstrap confidence intervals."""
    rng = np.random.default_rng(42)
    y_t = rng.normal(0, 1, size=100)
    y_p = y_t + rng.normal(0, 0.2, size=100)

    def mse_fn(yt, yp):
        return float(np.mean((yt - yp) ** 2))

    ci_res = bootstrap_ci(mse_fn, y_t, y_p, n_bootstraps=500, ci=0.95, seed=42)
    assert "estimate" in ci_res
    assert "mean" in ci_res
    assert "ci_lower" in ci_res
    assert "ci_upper" in ci_res
    assert "std" in ci_res

    assert ci_res["ci_lower"] <= ci_res["mean"] <= ci_res["ci_upper"]
    assert ci_res["std"] > 0.0

    # Degenerate case n=1
    ci_deg = bootstrap_ci(mse_fn, [1.0], [1.0])
    assert ci_deg["ci_lower"] == ci_deg["ci_upper"] == 0.0
