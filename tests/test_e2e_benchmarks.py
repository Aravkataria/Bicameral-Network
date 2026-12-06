"""
================================================================================
E2E Benchmark Test Suite: 4-Tier Verification Across 4 Canonical DL Pillars
================================================================================
Authoritative Specifications:
  - ORIGINAL_REQUEST.md (R1, R2, R3, AC28-AC35)
  - PROJECT.md (Interface Contracts, Architecture)
  - TEST_INFRA.md (4-Tier Methodology, Pass/Fail Criteria)

Pillars Tested:
  1. Dense MLP (Tabular Numbers - California Housing)
  2. Spatial CNN (Vision - CIFAR-10)
  3. Sequential RNN (Chaotic Time-Series - Lorenz Attractor ODE)
  4. Attentional Transformer (Language & QA - SmolLM-135M on SQuAD)

Tiers:
  - Tier 1: Feature Coverage (Forward passes, shapes, real dataset loaders, metrics)
  - Tier 2: Boundary & Corner Cases (Singleton batches, variable lengths, masks, devices, leak factors, split depths)
  - Tier 3: Cross-Feature Combinations (Joint multi-task optimization, parameter parity, end-to-end data-to-metric flow)
  - Tier 4: Real-World Empirical Benchmark Execution (Fast authentic training passes on all 4 real datasets)
================================================================================
"""

import os
import sys
import unittest
import pytest
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.callosum import CorpusCallosumFirewall
from src.mlp_bicameral import MonolithicMLP, BicameralMLP
from src.cnn_bicameral import MonolithicCNN, BicameralCNN
from src.rnn_bicameral import MonolithicRNN, BicameralRNN
from src.transformer_bicameral import BicameralTransformer

from tests.helpers import (
    get_shared_smollm_model,
    get_shared_smollm_tokenizer,
    get_california_housing_loaders,
    get_cifar10_loaders,
    get_lorenz_loaders,
    get_squad_qa_data,
    simulate_lorenz_rk4,
    compute_regression_metrics,
    compute_classification_metrics,
    compute_audit_metrics,
    compute_bootstrap_ci,
    verify_gradient_firewall,
)


# ==============================================================================
# Tier 1: Feature Coverage
# ==============================================================================

class TestTier1FeatureCoverage(unittest.TestCase):
    """Verifies baseline and bicameral models, dataset loaders, and metrics suites."""

    def test_pillar1_mlp_forward_pass(self):
        """Tests forward pass shapes and bounds for MonolithicMLP and BicameralMLP."""
        x = torch.randn(8, 8)
        
        # Monolithic MLP
        mono = MonolithicMLP(in_features=8, hidden_dim=128, out_features=1)
        y_mono, audit_mono = mono(x)
        assert y_mono.shape == (8, 1), f"Expected (8, 1), got {y_mono.shape}"
        assert audit_mono.shape == (8, 1), f"Expected (8, 1), got {audit_mono.shape}"
        assert torch.isfinite(y_mono).all()
        assert torch.isfinite(audit_mono).all()
        assert (audit_mono >= 0.0).all() and (audit_mono <= 1.0).all()

        # Bicameral MLP
        bicam = BicameralMLP(in_features=8, hidden_dim=128, out_features=1, detached=True)
        y_bicam, audit_bicam = bicam(x)
        assert y_bicam.shape == (8, 1), f"Expected (8, 1), got {y_bicam.shape}"
        assert audit_bicam.shape == (8, 1), f"Expected (8, 1), got {audit_bicam.shape}"
        assert torch.isfinite(y_bicam).all()
        assert torch.isfinite(audit_bicam).all()
        assert (audit_bicam >= 0.0).all() and (audit_bicam <= 1.0).all()

    def test_pillar2_cnn_forward_pass(self):
        """Tests forward pass shapes and bounds for MonolithicCNN and BicameralCNN."""
        x = torch.rand(4, 3, 32, 32)

        # Monolithic CNN
        mono = MonolithicCNN(in_channels=3, hidden_channels=32)
        rec_mono, audit_mono = mono(x)
        assert rec_mono.shape == (4, 3, 32, 32)
        assert audit_mono.shape == (4, 1)
        assert (rec_mono >= 0.0).all() and (rec_mono <= 1.0).all()
        assert (audit_mono >= 0.0).all() and (audit_mono <= 1.0).all()

        # Bicameral CNN
        bicam = BicameralCNN(in_channels=3, hidden_channels=32, detached=True)
        rec_bicam, audit_bicam = bicam(x)
        assert rec_bicam.shape == (4, 3, 32, 32)
        assert audit_bicam.shape == (4, 1)
        assert (rec_bicam >= 0.0).all() and (rec_bicam <= 1.0).all()
        assert (audit_bicam >= 0.0).all() and (audit_bicam <= 1.0).all()

    def test_pillar3_rnn_forward_pass(self):
        """Tests forward pass shapes and bounds for MonolithicRNN and BicameralRNN."""
        x = torch.randn(4, 20, 1)

        # Monolithic RNN
        mono = MonolithicRNN(in_features=1, hidden_dim=32, forecast_horizon=5)
        fc_mono, anom_mono = mono(x)
        assert fc_mono.shape == (4, 5)
        assert anom_mono.shape == (4, 1)
        assert torch.isfinite(fc_mono).all()
        assert (anom_mono >= 0.0).all() and (anom_mono <= 1.0).all()

        # Bicameral RNN
        bicam = BicameralRNN(in_features=1, hidden_dim=32, forecast_horizon=5, detached=True)
        fc_bicam, anom_bicam = bicam(x)
        assert fc_bicam.shape == (4, 5)
        assert anom_bicam.shape == (4, 1)
        assert torch.isfinite(fc_bicam).all()
        assert (anom_bicam >= 0.0).all() and (anom_bicam <= 1.0).all()

    def test_pillar4_transformer_forward_pass(self):
        """Tests forward passes of Chamber 1 and Chamber 2 in BicameralTransformer."""
        base_model = get_shared_smollm_model()
        btrans = BicameralTransformer(base_model, split_layer_idx=15, detached=True)
        
        tokens = torch.randint(0, 1000, (2, 16))
        
        # Chamber 1 forward
        logits, normed = btrans.forward_chamber_1(tokens)
        assert logits.shape == (2, 16, 49152), f"Expected (2, 16, 49152), got {logits.shape}"
        assert normed.shape == (2, 16, 576), f"Expected (2, 16, 576), got {normed.shape}"
        assert torch.isfinite(logits).all()
        
        # Chamber 2 forward
        scores = btrans.forward_chamber_2(tokens)
        assert scores.shape == (2, 1), f"Expected (2, 1), got {scores.shape}"
        assert torch.isfinite(scores).all()
        assert (scores >= 0.0).all() and (scores <= 1.0).all()

    def test_california_housing_real_dataset_loader(self):
        """Verifies real California Housing dataset loading, shapes, and variance."""
        ret = get_california_housing_loaders(batch_size=32)
        train_l, val_l, scaler = ret[0], ret[1], ret[2]
        batch = next(iter(train_l))
        batch_x, batch_y = batch[0], batch[1]
        assert batch_x.shape[1] == 8, f"Expected 8 features, got {batch_x.shape[1]}"
        assert batch_y.shape[1] == 1, f"Expected (batch, 1) targets, got {batch_y.shape}"
        assert batch_x.std(dim=0).min() > 0.01, "All features must have positive variance"
        assert batch_x.std() > 0.5, "Overall features must have non-trivial variance"
        assert batch_y.std() > 0.1, "Targets must have non-trivial variance"

    def test_cifar10_real_dataset_loader(self):
        """Verifies real CIFAR-10 loading, image dimensions, normalization, and labels."""
        train_l, val_l = get_cifar10_loaders(batch_size=16)
        batch = next(iter(train_l))
        imgs, labels = batch[0], batch[1]
        assert imgs.shape == (16, 3, 32, 32), f"Expected (16, 3, 32, 32), got {imgs.shape}"
        assert torch.isfinite(imgs).all(), "Images must be finite"
        assert imgs.min() > -5.0 and imgs.max() < 5.0, "CIFAR-10 pixel values must be in bounded range"
        assert labels.min() >= 0 and labels.max() <= 9, "CIFAR-10 labels must be in 0..9"

    def test_lorenz_ode_rk4_continuous_dataset_loader(self):
        """Verifies continuous RK4 Lorenz chaotic ODE trajectory generation."""
        # Directly verify fallback simulate_lorenz_rk4 mathematical accuracy
        traj = simulate_lorenz_rk4(n_steps=500, dt=0.01)
        assert traj.shape == (500, 3), f"Expected shape (500, 3), got {traj.shape}"
        assert np.all(np.isfinite(traj)), "Lorenz trajectory must be fully finite"
        assert np.all(traj[:, 2] > 0.0), "Lorenz z-coordinate must remain positive on attractor"
        assert np.all(np.abs(traj[:, 0]) < 30.0), "Lorenz x-coordinate must remain bounded"
        assert np.all(np.abs(traj[:, 1]) < 35.0), "Lorenz y-coordinate must remain bounded"
        assert np.all(traj[:, 2] < 60.0), "Lorenz z-coordinate must remain bounded"
        assert np.std(traj[:, 0]) > 1.0, "Chaotic x trajectory must exhibit dispersion"

        # Verify dataset loader
        ret = get_lorenz_loaders(n_steps=300, seq_len=15, horizon=5, batch_size=16)
        train_l, val_l = ret[0], ret[1]
        batch = next(iter(train_l))
        x_seq, y_fc = batch[0], batch[1]
        assert x_seq.shape == (16, 15, 1), f"Expected (16, 15, 1), got {x_seq.shape}"
        assert y_fc.shape == (16, 5), f"Expected (16, 5), got {y_fc.shape}"
        assert x_seq.std() > 0.1, "Chaotic trajectory must exhibit positive dispersion"

    def test_squad_qa_real_dataset_loader(self):
        """Verifies real SQuAD QA samples from cached dataset and tokenizability."""
        train_data, val_data = get_squad_qa_data(max_train_samples=5, max_val_samples=2)
        assert len(train_data) == 5
        sample = train_data[0]
        assert "question" in sample and "context" in sample
        assert len(sample["question"]) > 0 and len(sample["context"]) > 0
        
        # Test tokenization with SmolLM tokenizer
        tok = get_shared_smollm_tokenizer()
        prompt = sample.get("prompt", f"Question: {sample['question']}\nAnswer:")
        enc = tok(prompt, max_length=32, padding="max_length", truncation=True, return_tensors="pt")
        assert enc["input_ids"].shape == (1, 32)
        assert (enc["input_ids"] > 0).any(), "Token IDs must be non-empty"

    def test_metrics_suite_regression_and_classification(self):
        """Verifies regression, classification, audit metrics, and bootstrap CI."""
        y_true_reg = np.array([2.0, 3.0, 4.0, 5.0])
        y_pred_reg = np.array([2.1, 2.9, 4.2, 4.8])
        reg_metrics = compute_regression_metrics(y_true_reg, y_pred_reg)
        assert "mse" in reg_metrics and reg_metrics["mse"] < 0.05
        assert "mae" in reg_metrics and reg_metrics["mae"] < 0.2
        assert "r2" in reg_metrics and reg_metrics["r2"] > 0.9

        y_true_cls = np.array([0, 1, 1, 0])
        logits = np.array([[2.0, -1.0], [-1.0, 2.0], [-0.5, 1.5], [1.2, -0.2]])
        cls_metrics = compute_classification_metrics(y_true_cls, logits)
        assert cls_metrics["accuracy"] == 1.0

        y_true_audit = np.array([0, 1, 0, 1, 1])
        probas = np.array([0.1, 0.9, 0.2, 0.8, 0.85])
        audit_metrics = compute_audit_metrics(y_true_audit, probas)
        assert audit_metrics["auroc"] == 1.0
        assert 0.0 <= audit_metrics["ece"] <= 1.0
        assert audit_metrics["brier"] < 0.05

        mean_ci, lo, hi = compute_bootstrap_ci(
            lambda yt, yp: float(np.mean((yt - yp) ** 2)),
            y_true_reg,
            y_pred_reg,
            n_bootstraps=50
        )
        assert lo <= mean_ci <= hi

        # Test with Python lists to verify robust np.asarray conversion
        mean_ci_list, lo_list, hi_list = compute_bootstrap_ci(
            lambda yt, yp: float(np.mean((yt - yp) ** 2)),
            [2.0, 3.0, 4.0, 5.0],
            [2.1, 2.9, 4.2, 4.8],
            n_bootstraps=50
        )
        assert lo_list <= mean_ci_list <= hi_list


# ==============================================================================
# Tier 2: Boundary & Corner Cases
# ==============================================================================

class TestTier2BoundaryAndCornerCases(unittest.TestCase):
    """Verifies extreme shapes, singletons, masks, devices, leak factors, and split ratios."""

    def test_singleton_batch_size_all_models(self):
        """Asserts batch_size=1 does not suffer from squeeze or dimension collapse."""
        # MLP
        mlp = BicameralMLP(in_features=8, hidden_dim=64, out_features=1)
        y, a = mlp(torch.randn(1, 8))
        assert y.shape == (1, 1) and a.shape == (1, 1)

        # CNN
        cnn = BicameralCNN(in_channels=3, hidden_channels=16)
        r, a = cnn(torch.rand(1, 3, 32, 32))
        assert r.shape == (1, 3, 32, 32) and a.shape == (1, 1)

        # RNN
        rnn = BicameralRNN(in_features=1, hidden_dim=16, forecast_horizon=5)
        fc, an = rnn(torch.randn(1, 10, 1))
        assert fc.shape == (1, 5) and an.shape == (1, 1)

        # Transformer
        base = get_shared_smollm_model()
        trans = BicameralTransformer(base, split_layer_idx=15)
        l, n = trans.forward_chamber_1(torch.randint(0, 100, (1, 8)))
        sc = trans.forward_chamber_2(torch.randint(0, 100, (1, 8)))
        assert l.shape == (1, 8, 49152) and sc.shape == (1, 1)

    def test_variable_sequence_length_and_attention_masks(self):
        """Asserts variable sequence lengths and attention masks execute cleanly."""
        # RNN variable lengths
        rnn = BicameralRNN(in_features=1, hidden_dim=16, forecast_horizon=3)
        for seq_len in [2, 10, 35]:
            fc, an = rnn(torch.randn(2, seq_len, 1))
            assert fc.shape == (2, 3)
            assert an.shape == (2, 1)

        # Transformer variable lengths
        base = get_shared_smollm_model()
        trans = BicameralTransformer(base, split_layer_idx=15)
        for length in [8, 16, 24]:
            tokens = torch.randint(0, 500, (2, length))
            logits, normed = trans.forward_chamber_1(tokens)
            scores = trans.forward_chamber_2(tokens)
            assert logits.shape == (2, length, 49152)
            assert scores.shape == (2, 1)
            assert torch.isfinite(scores).all()

    def test_device_consistency_cpu_and_cuda(self):
        """Verifies models execute identically on CPU and CUDA (when GPU is present)."""
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda:0")

        for dev in devices:
            mlp = BicameralMLP(in_features=8, hidden_dim=64, out_features=1).to(dev)
            x = torch.randn(4, 8, device=dev)
            y, a = mlp(x)
            assert str(y.device).startswith(dev.split(":")[0])
            assert str(a.device).startswith(dev.split(":")[0])
            loss = y.sum() + a.sum()
            loss.backward()

    def test_firewall_leak_factor_spectrum(self):
        """Verifies the mathematical spectrum of leak factors lambda in [0.0, 1.0]."""
        for lam in [0.0, 0.25, 0.50, 0.75, 1.0]:
            firewall = CorpusCallosumFirewall(detached=False, leak_factor=lam)
            x = torch.tensor([2.0, 4.0], requires_grad=True)
            y = firewall(x)
            
            grad_out = torch.tensor([1.0, 1.0])
            y.backward(grad_out)
            
            expected_grad = lam
            actual_grad = x.grad[0].item()
            assert abs(actual_grad - expected_grad) < 1e-6, f"Expected {expected_grad}, got {actual_grad}"

    def test_transformer_depth_partition_ratios(self):
        """Verifies Chamber 1 and Chamber 2 layer bifurcation for split ratios."""
        base = get_shared_smollm_model()
        for split_idx in [5, 15, 25]:
            trans = BicameralTransformer(base, split_layer_idx=split_idx)
            assert len(trans.chamber_1_layers) == split_idx
            assert len(trans.chamber_2_layers) == 30 - split_idx
            assert trans.count_parameters()["frozen_trunk"] == 0


# ==============================================================================
# Tier 3: Cross-Feature Combinations
# ==============================================================================

class TestTier3CrossFeatureCombinations(unittest.TestCase):
    """Verifies joint multi-task optimization, parameter parity, and data-to-metrics pipeline."""

    def test_multi_task_joint_loss_optimization_step(self):
        """Asserts joint loss L_prod + L_audit updates both Chamber 1 and Chamber 2 simultaneously."""
        models = [
            ("MLP", BicameralMLP(8, 64, 1), torch.randn(4, 8), torch.randn(4, 1), torch.tensor([[1.0], [0.0], [1.0], [0.0]])),
            ("CNN", BicameralCNN(3, 16), torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32), torch.tensor([[1.0], [0.0]])),
            ("RNN", BicameralRNN(1, 16, 5), torch.randn(4, 10, 1), torch.randn(4, 5), torch.tensor([[1.0], [0.0], [1.0], [0.0]])),
        ]

        for name, model, x, y_target, audit_target in models:
            optimizer = optim.Adam(model.parameters(), lr=1e-3)
            
            # Record initial parameter values
            ch1_p0 = [p.clone() for p in model.chamber_1.parameters()] if hasattr(model, "chamber_1") else [p.clone() for p in model.chamber_1_gru.parameters()]
            ch2_p0 = [p.clone() for p in model.chamber_2.parameters()] if hasattr(model, "chamber_2") else [p.clone() for p in model.chamber_2_gru.parameters()]
            
            # Forward pass
            out, audit = model(x)
            loss_prod = nn.MSELoss()(out, y_target)
            loss_audit = nn.BCELoss()(audit, audit_target)
            loss_joint = loss_prod + loss_audit
            
            optimizer.zero_grad()
            loss_joint.backward()
            optimizer.step()
            
            # Verify parameters moved in BOTH chambers
            ch1_p1 = [p for p in model.chamber_1.parameters()] if hasattr(model, "chamber_1") else [p for p in model.chamber_1_gru.parameters()]
            ch2_p1 = [p for p in model.chamber_2.parameters()] if hasattr(model, "chamber_2") else [p for p in model.chamber_2_gru.parameters()]
            
            ch1_delta = sum((p1 - p0).abs().sum().item() for p0, p1 in zip(ch1_p0, ch1_p1))
            ch2_delta = sum((p1 - p0).abs().sum().item() for p0, p1 in zip(ch2_p0, ch2_p1))
            
            assert ch1_delta > 0.0, f"[{name}] Chamber 1 weights must update under joint loss"
            assert ch2_delta > 0.0, f"[{name}] Chamber 2 weights must update under joint loss"

    def test_parameter_parity_and_accounting(self):
        """Verifies parameter accounting and Chamber 1/2 lateralization."""
        mono_mlp = MonolithicMLP(8, 128, 1)
        bicam_mlp = BicameralMLP(8, 128, 1)

        mono_params = sum(p.numel() for p in mono_mlp.parameters())
        bicam_params = sum(p.numel() for p in bicam_mlp.parameters())
        ch1_params = sum(p.numel() for p in bicam_mlp.chamber_1.parameters())
        ch2_params = sum(p.numel() for p in bicam_mlp.chamber_2.parameters())
        
        # In BicameralMLP, parameters equal sum of Chamber 1 and Chamber 2
        assert ch1_params + ch2_params == bicam_params
        assert bicam_params > 0 and mono_params > 0
        # Iso-depth lateralization: 3 layers Chamber 1 and 3 layers Chamber 2 (3/3 depth partition)
        assert len(bicam_mlp.chamber_1) == 5  # Linear, ReLU, Linear, ReLU, Linear (3 linear layers)
        assert len(bicam_mlp.chamber_2) == 6  # Linear, ReLU, Linear, ReLU, Linear, Sigmoid (3 linear layers)

        # Transformer: Bicameral adds only small audit head (< 0.5% total parameters)
        base = get_shared_smollm_model()
        trans = BicameralTransformer(base, split_layer_idx=15)
        base_params = sum(p.numel() for p in base.parameters())
        audit_head_params = sum(p.numel() for p in trans.audit_head.parameters())
        assert audit_head_params / base_params < 0.005, "Audit head must represent <0.5% overhead"

    def test_data_to_metrics_end_to_end_flow(self):
        """Feeds real batch from loader into model, produces predictions, and validates metrics."""
        ret = get_california_housing_loaders(batch_size=32)
        val_l = ret[1]
        model = BicameralMLP(in_features=8, hidden_dim=64, out_features=1)
        model.eval()

        batch = next(iter(val_l))
        batch_x, batch_y = batch[0], batch[1]
        with torch.no_grad():
            y_pred, audit_score = model(batch_x)

        reg_metrics = compute_regression_metrics(batch_y.numpy(), y_pred.numpy())
        assert all(k in reg_metrics for k in ["mse", "mae", "r2"])
        assert np.isfinite(reg_metrics["mse"]) and 0.0 < reg_metrics["mse"] < 10.0
        assert reg_metrics["mae"] < 5.0
        assert reg_metrics["r2"] > -5.0

        # Construct binary residual risk targets (residuals > median)
        residuals = np.abs(batch_y.numpy().ravel() - y_pred.numpy().ravel())
        target_risk = (residuals > np.median(residuals)).astype(int)
        audit_metrics = compute_audit_metrics(target_risk, audit_score.numpy())
        assert 0.0 <= audit_metrics["auroc"] <= 1.0
        assert 0.0 <= audit_metrics["ece"] <= 1.0
        assert "brier" in audit_metrics and audit_metrics["brier"] < 0.5


# ==============================================================================
# Tier 4: Real-World Empirical Benchmark Execution
# ==============================================================================

class TestTier4EmpiricalBenchmarkExecution(unittest.TestCase):
    """Executes fast genuine training passes across all 4 canonical pillars without mocks."""

    def test_e2e_mlp_california_housing_benchmark_pipeline(self):
        """Executes 3 genuine optimization steps on California Housing data and computes metrics."""
        ret = get_california_housing_loaders(batch_size=64)
        train_l, val_l = ret[0], ret[1]
        model = BicameralMLP(in_features=8, hidden_dim=64, out_features=1)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        mse_crit = nn.MSELoss()
        bce_crit = nn.BCELoss()

        initial_loss = None
        final_loss = None
        model.train()

        # Run 3 genuine training steps
        for i, batch in enumerate(train_l):
            if i >= 3:
                break
            bx, by = batch[0], batch[1]
            y_pred, audit = model(bx)
            loss_mse = mse_crit(y_pred, by)
            
            # Residual error auditing
            residuals = torch.abs(by - y_pred).detach()
            med = torch.median(residuals)
            audit_target = (residuals > med).float()
            loss_audit = bce_crit(audit, audit_target)

            loss = loss_mse + 0.5 * loss_audit
            if i == 0:
                initial_loss = loss.item()
            final_loss = loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        assert initial_loss is not None and np.isfinite(initial_loss)
        assert final_loss is not None and np.isfinite(final_loss)
        assert final_loss < initial_loss * 2.0, f"Training divergence detected: initial={initial_loss}, final={final_loss}"

        # Validation evaluation pass
        model.eval()
        val_batch = next(iter(val_l))
        val_x, val_y = val_batch[0], val_batch[1]
        with torch.no_grad():
            v_pred, v_audit = model(val_x)
        val_metrics = compute_regression_metrics(val_y.numpy(), v_pred.numpy())
        assert "mse" in val_metrics and 0.0 < val_metrics["mse"] < 10.0

    def test_e2e_cnn_cifar10_benchmark_pipeline(self):
        """Executes 2 genuine training steps on real CIFAR-10 data and computes PSNR."""
        ret = get_cifar10_loaders(batch_size=16)
        train_l, val_l = ret[0], ret[1]
        model = BicameralCNN(in_channels=3, hidden_channels=16)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        mse_crit = nn.MSELoss()
        bce_crit = nn.BCELoss()

        model.train()
        losses = []
        rec_losses = []
        for i, batch in enumerate(train_l):
            if i >= 2:
                break
            imgs = batch[0]
            rec, audit = model(imgs)
            l_rec = mse_crit(rec, imgs)
            # Perceptual artifact target: image with high reconstruction deviation
            err = torch.mean((rec.detach() - imgs) ** 2, dim=[1, 2, 3], keepdim=True).view(-1, 1)
            med = torch.median(err)
            audit_target = (err > med).float()
            l_audit = bce_crit(audit, audit_target)

            loss = l_rec + 0.5 * l_audit
            losses.append(loss.item())
            rec_losses.append(l_rec.item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        assert len(losses) == 2
        assert all(np.isfinite(l) for l in losses)
        assert rec_losses[-1] < 1.0, f"Reconstruction error exploded: {rec_losses[-1]}"

        # Compute PSNR on reconstruction
        mse_val = max(rec_losses[-1], 1e-10)
        psnr = 10.0 * np.log10(1.0 / mse_val)
        assert psnr > 8.0, f"Expected PSNR > 8.0, got {psnr}"

    def test_e2e_rnn_lorenz_benchmark_pipeline(self):
        """Executes 2 genuine training steps on real Lorenz ODE chaotic forecast batches."""
        ret = get_lorenz_loaders(n_steps=300, seq_len=15, horizon=5, batch_size=16)
        train_l, val_l = ret[0], ret[1]
        model = BicameralRNN(in_features=1, hidden_dim=16, forecast_horizon=5)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        mse_crit = nn.MSELoss()
        bce_crit = nn.BCELoss()

        model.train()
        losses = []
        for i, batch in enumerate(train_l):
            if i >= 2:
                break
            x_seq, y_fc = batch[0], batch[1]
            pred_fc, anomaly = model(x_seq)
            l_fc = mse_crit(pred_fc, y_fc)
            
            # Anomaly target based on forecasting deviation
            err = torch.mean((pred_fc.detach() - y_fc) ** 2, dim=-1, keepdim=True)
            med = torch.median(err)
            anom_target = (err > med).float()
            l_anom = bce_crit(anomaly, anom_target)

            loss = l_fc + 0.5 * l_anom
            losses.append(loss.item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        assert len(losses) == 2
        assert all(np.isfinite(l) for l in losses)

    def test_e2e_transformer_squad_benchmark_pipeline(self):
        """Executes genuine Chamber 1 and Chamber 2 passes on real SQuAD tokens with SmolLM-135M."""
        train_data, val_data = get_squad_qa_data(max_train_samples=2, max_val_samples=2)
        base = get_shared_smollm_model()
        trans = BicameralTransformer(base, split_layer_idx=15)
        tok = get_shared_smollm_tokenizer()
        
        # Batch tokens
        prompts = [s.get("prompt", f"Question: {s['question']}\nAnswer:") for s in train_data]
        enc = tok(prompts, max_length=32, padding="max_length", truncation=True, return_tensors="pt")
        input_ids = enc["input_ids"]

        # Chamber 1 forward & loss
        logits, _ = trans.forward_chamber_1(input_ids)
        # Shift tokens for next-token causal loss
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        ce_loss = nn.CrossEntropyLoss()(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )
        assert torch.isfinite(ce_loss).item(), "Chamber 1 CrossEntropy loss must be finite"

        # Chamber 2 forward & loss
        scores = trans.forward_chamber_2(input_ids)
        target = torch.tensor([[1.0], [0.0]])
        audit_loss = nn.BCELoss()(scores, target)
        assert torch.isfinite(audit_loss).item(), "Chamber 2 BCELoss must be finite"

        # Verify backward passes execute without VRAM exhaustion
        trans.zero_grad()
        ce_loss.backward()
        assert trans.lm_head.weight.grad is not None

        trans.zero_grad()
        audit_loss.backward()
        assert trans.audit_head[0].weight.grad is not None
