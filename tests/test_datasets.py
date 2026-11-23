"""
Unit tests for Bicameral Networks empirical dataset pipelines (src/common/datasets.py).
"""

import numpy as np
import pytest
import torch
from src.common.datasets import (
    get_california_housing_loaders,
    get_cifar10_loaders,
    integrate_lorenz_rk4,
    get_lorenz_loaders,
    get_squad_qa_data,
)


def test_california_housing_loaders():
    """Verifies California Housing loader shapes, splits, and anti-leakage scaling."""
    batch_size = 64
    val_split = 0.2

    # Test default mode (returns batch_x, batch_y)
    train_loader, val_loader, scaler = get_california_housing_loaders(
        batch_size=batch_size, val_split=val_split, random_state=42
    )

    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    assert n_train == 16512, f"Expected 16512 train samples, got {n_train}"
    assert n_val == 4128, f"Expected 4128 val samples, got {n_val}"

    bx, by = next(iter(train_loader))
    assert bx.shape == (batch_size, 8)
    assert by.shape == (batch_size, 1)
    assert bx.dtype == torch.float32
    assert by.dtype == torch.float32

    # Anti-leakage: scaler fitted strictly on train
    assert hasattr(scaler, "mean_")
    assert len(scaler.mean_) == 8

    # Test outlier label mode
    tr_out, val_out, _ = get_california_housing_loaders(
        batch_size=batch_size, return_outlier_labels=True
    )
    bx_o, by_o, bout_o = next(iter(tr_out))
    assert bout_o.shape == (batch_size, 1)
    outlier_rate = float(torch.mean(tr_out.dataset.tensors[2]))
    assert 0.10 <= outlier_rate <= 0.20, f"Unexpected outlier rate {outlier_rate}"


def test_cifar10_loaders():
    """Verifies CIFAR-10 loader shapes, bounds [0, 1], and sample counts."""
    batch_size = 32
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=batch_size, num_workers=0
    )

    assert len(train_loader.dataset) == 50000
    assert len(test_loader.dataset) == 10000

    images, labels = next(iter(train_loader))
    assert images.shape == (batch_size, 3, 32, 32)
    assert labels.shape == (batch_size,)
    assert images.dtype == torch.float32
    assert labels.dtype == torch.int64

    # Images must be bounded in [0, 1] for autoencoder reconstruction
    assert images.min() >= 0.0 and images.max() <= 1.0


def test_lorenz_rk4_ode_integration():
    """Verifies continuous 4th-order Runge-Kutta numerical integration of the chaotic Lorenz system."""
    n_steps = 5000
    dt = 0.01
    traj = integrate_lorenz_rk4(n_steps=n_steps, dt=dt)

    assert traj.shape == (n_steps, 3)
    assert traj.dtype == np.float32

    # Verify physical bounds on strange attractor
    assert -25.0 < traj[:, 0].min() and traj[:, 0].max() < 25.0
    assert -35.0 < traj[:, 1].min() and traj[:, 1].max() < 35.0
    assert 0.0 < traj[:, 2].min() and traj[:, 2].max() < 60.0


def test_lorenz_loaders_temporal_continuity():
    """Verifies temporal sequence windowing and chronological partitioning."""
    seq_len = 25
    horizon = 5
    batch_size = 64

    # Default mode: returns (train_loader, val_loader)
    train_loader, val_loader = get_lorenz_loaders(
        n_steps=5000, seq_len=seq_len, horizon=horizon, batch_size=batch_size
    )

    bx, by = next(iter(train_loader))
    assert bx.shape == (batch_size, seq_len, 1)
    assert by.shape == (batch_size, horizon)

    # Metadata and anomaly mode
    tr_meta, val_meta, meta = get_lorenz_loaders(
        n_steps=5000,
        seq_len=seq_len,
        horizon=horizon,
        batch_size=batch_size,
        return_metadata=True,
        return_anomaly_labels=True,
    )
    bx_a, by_a, ba_a = next(iter(tr_meta))
    assert ba_a.shape == (batch_size, 1)
    assert meta["n_train_windows"] > 0
    assert meta["n_val_windows"] > 0
    assert meta["anomaly_prob"] == 0.3


def test_squad_qa_data_extraction():
    """Verifies SQuAD closed-book QA extraction, token tensors, and prompt formatting."""
    max_train = 50
    max_val = 20
    train_samples, val_samples = get_squad_qa_data(
        max_train_samples=max_train, max_val_samples=max_val, seed=42
    )

    assert len(train_samples) == max_train
    assert len(val_samples) == max_val

    sample = train_samples[0]
    assert "id" in sample
    assert "question" in sample
    assert "answers" in sample
    assert "best_answer" in sample
    assert "prompt" in sample
    assert "input_ids" in sample
    assert "attention_mask" in sample
    assert sample["input_ids"].shape == (64,)
    assert sample["prompt"].startswith("Question: ")
    assert sample["prompt"].endswith("\nAnswer:")
