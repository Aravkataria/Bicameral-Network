"""
================================================================================
Common Shared Utilities for Bicameral Networks
================================================================================
"""

from .firewall_check import verify_gradient_firewall
from .metrics import (
    compute_regression_metrics,
    compute_auroc,
    compute_ece,
    compute_brier_score,
    compute_audit_metrics,
    compute_classification_metrics,
    bootstrap_ci,
)
from .datasets import (
    get_california_housing_loaders,
    get_cifar10_loaders,
    integrate_lorenz_rk4,
    get_lorenz_loaders,
    get_squad_qa_data,
    get_squad_qa_loaders,
)

__all__ = [
    "verify_gradient_firewall",
    "compute_regression_metrics",
    "compute_auroc",
    "compute_ece",
    "compute_brier_score",
    "compute_audit_metrics",
    "compute_classification_metrics",
    "bootstrap_ci",
    "get_california_housing_loaders",
    "get_cifar10_loaders",
    "integrate_lorenz_rk4",
    "get_lorenz_loaders",
    "get_squad_qa_data",
    "get_squad_qa_loaders",
]
