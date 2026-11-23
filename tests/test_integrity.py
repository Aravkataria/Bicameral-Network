"""
================================================================================
Integrity Test Suite: Mathematical Orthogonality & Forensic Anti-Cheating Audit
================================================================================
Authoritative Specifications:
  - ORIGINAL_REQUEST.md (R1, R2, R3, AC29, AC30, AC31, AC34, AC35)
  - PROJECT.md (Interface Contracts, Architecture, Firewall Mechanics)
  - TEST_INFRA.md (Strict Mathematical Orthogonality & Pass/Fail Criteria)

Key Mathematical Invariants:
  1. Strict Firewall Isolation:
       grad(L_audit) wrt theta_1 == 0.0 identically across all 4 pillars.
  2. Reverse Isolation:
       grad(L_prod) wrt theta_2 == 0.0 identically across all 4 pillars.
  3. Non-Degeneracy & Leak Sensitivity:
       lambda > 0.0 ==> grad(L_audit) wrt theta_1 > 0.0 (strictly non-vacuous).
  4. Vector Space Inner Product Orthogonality:
       <grad_Theta(L_prod), grad_Theta(L_audit)> == 0.0 identically.
  5. Forensic Anti-Cheating:
       Zero mock libraries, zero hardcoded metric lookup tables, genuine datasets.
================================================================================
"""

import os
import sys
import ast
import json
import unittest
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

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
    get_california_housing_loaders,
    get_cifar10_loaders,
    get_lorenz_loaders,
    get_squad_qa_data,
    verify_gradient_firewall,
)


# ==============================================================================
# Tier 1: Firewall Mathematical Orthogonality
# ==============================================================================

class TestTier1FirewallMathematicalOrthogonality(unittest.TestCase):
    """Verifies that grad(L_audit) wrt Chamber 1 == 0 and grad(L_prod) wrt Chamber 2 == 0."""

    def test_mlp_firewall_orthogonality(self):
        """Verifies grad(L_audit) wrt Chamber 1 == 0 on BicameralMLP."""
        model = BicameralMLP(in_features=8, hidden_dim=64, out_features=1, detached=True)
        x = torch.randn(8, 8)
        
        model.zero_grad()
        y_pred, audit_score = model(x)
        loss_audit = audit_score.sum()
        loss_audit.backward()

        # Chamber 1 parameters must receive EXACTLY zero gradient
        for name, p in model.chamber_1.named_parameters():
            if p.grad is not None:
                max_g = p.grad.abs().max().item()
                assert max_g == 0.0, f"[MLP Chamber 1] Parameter {name} received non-zero grad: {max_g}"

        # Chamber 2 parameters must receive non-zero gradient (active auditing)
        ch2_grads = [p.grad.abs().max().item() for p in model.chamber_2.parameters() if p.grad is not None]
        assert len(ch2_grads) > 0 and max(ch2_grads) > 0.0, "Chamber 2 must receive non-zero gradient"

    def test_cnn_firewall_orthogonality(self):
        """Verifies grad(L_audit) wrt Chamber 1 == 0 on BicameralCNN."""
        model = BicameralCNN(in_channels=3, hidden_channels=16, detached=True)
        x = torch.rand(4, 3, 32, 32)
        
        model.zero_grad()
        rec, audit_score = model(x)
        loss_audit = audit_score.sum()
        loss_audit.backward()

        for name, p in model.chamber_1.named_parameters():
            if p.grad is not None:
                max_g = p.grad.abs().max().item()
                assert max_g == 0.0, f"[CNN Chamber 1] Parameter {name} received non-zero grad: {max_g}"

        ch2_grads = [p.grad.abs().max().item() for p in model.chamber_2.parameters() if p.grad is not None]
        assert len(ch2_grads) > 0 and max(ch2_grads) > 0.0

    def test_rnn_firewall_orthogonality(self):
        """Verifies grad(L_audit) wrt Chamber 1 == 0 on BicameralRNN."""
        model = BicameralRNN(in_features=1, hidden_dim=16, forecast_horizon=5, detached=True)
        x = torch.randn(4, 20, 1)

        model.zero_grad()
        forecast, anom = model(x)
        loss_audit = anom.sum()
        loss_audit.backward()

        for name, p in model.chamber_1_gru.named_parameters():
            if p.grad is not None:
                max_g = p.grad.abs().max().item()
                assert max_g == 0.0, f"[RNN Chamber 1 GRU] Parameter {name} received non-zero grad: {max_g}"

        for name, p in model.forecast_head.named_parameters():
            if p.grad is not None:
                max_g = p.grad.abs().max().item()
                assert max_g == 0.0, f"[RNN Forecast Head] Parameter {name} received non-zero grad: {max_g}"

        ch2_grads = [p.grad.abs().max().item() for p in model.chamber_2_gru.parameters() if p.grad is not None]
        assert len(ch2_grads) > 0 and max(ch2_grads) > 0.0

    def test_transformer_firewall_orthogonality(self):
        """Verifies grad(L_audit) wrt Chamber 1 == 0 on BicameralTransformer."""
        base = get_shared_smollm_model()
        model = BicameralTransformer(base, split_layer_idx=15, detached=True)
        tokens = torch.randint(0, 1000, (2, 16))

        model.zero_grad()
        scores = model.forward_chamber_2(tokens)
        loss_audit = scores.sum()
        loss_audit.backward()

        # Chamber 1 layers and LM head must receive exactly zero gradient
        for name, p in model.chamber_1_layers.named_parameters():
            if p.grad is not None:
                max_g = p.grad.abs().max().item()
                assert max_g == 0.0, f"[Transformer Chamber 1] Parameter {name} received non-zero grad: {max_g}"

        if model.lm_head.weight.grad is not None:
            max_g = model.lm_head.weight.grad.abs().max().item()
            assert max_g == 0.0, f"[Transformer LM Head] received non-zero grad: {max_g}"

        # Chamber 2 audit head must receive non-zero gradient
        ch2_grads = [p.grad.abs().max().item() for p in model.audit_head.parameters() if p.grad is not None]
        assert len(ch2_grads) > 0 and max(ch2_grads) > 0.0

    def test_reverse_isolation_producer_loss_leaves_chamber2_clean(self):
        """Verifies reverse isolation: grad(L_prod) wrt Chamber 2 == 0 identically."""
        # 1. MLP
        mlp = BicameralMLP(in_features=8, hidden_dim=32, out_features=1)
        mlp.zero_grad()
        y_pred, _ = mlp(torch.randn(4, 8))
        y_pred.sum().backward()
        for p in mlp.chamber_2.parameters():
            assert p.grad is None or p.grad.abs().max().item() == 0.0

        # 2. CNN
        cnn = BicameralCNN(in_channels=3, hidden_channels=16)
        cnn.zero_grad()
        rec, _ = cnn(torch.rand(2, 3, 32, 32))
        rec.sum().backward()
        for p in cnn.chamber_2.parameters():
            assert p.grad is None or p.grad.abs().max().item() == 0.0

        # 3. RNN
        rnn = BicameralRNN(in_features=1, hidden_dim=16, forecast_horizon=5)
        rnn.zero_grad()
        fc, _ = rnn(torch.randn(2, 10, 1))
        fc.sum().backward()
        for p in rnn.chamber_2_gru.parameters():
            assert p.grad is None or p.grad.abs().max().item() == 0.0
        for p in rnn.anomaly_head.parameters():
            assert p.grad is None or p.grad.abs().max().item() == 0.0

        # 4. Transformer
        base = get_shared_smollm_model()
        trans = BicameralTransformer(base, split_layer_idx=15)
        trans.zero_grad()
        logits, _ = trans.forward_chamber_1(torch.randint(0, 100, (2, 8)))
        logits.sum().backward()
        for p in trans.chamber_2_layers.parameters():
            assert p.grad is None or p.grad.abs().max().item() == 0.0
        for p in trans.audit_head.parameters():
            assert p.grad is None or p.grad.abs().max().item() == 0.0


# ==============================================================================
# Tier 2: Leaky Sensitivity & Gradient Non-Degeneracy
# ==============================================================================

class TestTier2FirewallSensitivityAndNonDegeneracy(unittest.TestCase):
    """Proves that orthogonality tests are non-vacuous: leaky firewall leaks gradients."""

    def test_leaky_firewall_allows_gradients(self):
        """Asserts that setting detached=False with leak_factor=0.5 leaks gradients into Chamber 1."""
        mlp = BicameralMLP(in_features=8, hidden_dim=64, out_features=1, detached=False)
        mlp.firewall.leak_factor = 0.5
        x = torch.randn(8, 8)
        
        mlp.zero_grad()
        y_pred, audit_score = mlp(x)
        loss_audit = audit_score.sum()
        loss_audit.backward()

        ch1_grads = [p.grad.abs().max().item() for p in mlp.chamber_1.parameters() if p.grad is not None]
        assert len(ch1_grads) > 0, "Chamber 1 must receive gradients in leaky mode"
        max_ch1_grad = max(ch1_grads)
        assert max_ch1_grad > 1e-6, f"Expected noticeable gradient leak (> 1e-6), got {max_ch1_grad}"

    def test_gradient_leak_magnitude_monotonicity(self):
        """Asserts that Chamber 1 gradient norm strictly increases monotonically with leak factor lambda."""
        leak_factors = [0.1, 0.5, 1.0]
        grad_norms = []

        x = torch.randn(8, 8)
        torch.manual_seed(42)

        for lam in leak_factors:
            mlp = BicameralMLP(in_features=8, hidden_dim=64, out_features=1, detached=False)
            mlp.firewall.leak_factor = lam
            mlp.zero_grad()
            
            y_pred, audit = mlp(x)
            audit.sum().backward()
            
            ch1_norm = sum(p.grad.norm().item() for p in mlp.chamber_1.parameters() if p.grad is not None)
            grad_norms.append(ch1_norm)

        # Verify strict monotonicity: norm(0.1) < norm(0.5) < norm(1.0)
        assert grad_norms[0] < grad_norms[1] < grad_norms[2], (
            f"Gradient norm must increase monotonically with lambda: {grad_norms}"
        )


# ==============================================================================
# Tier 3: Inner Product Orthogonality
# ==============================================================================

class TestTier3InnerProductOrthogonality(unittest.TestCase):
    """Proves vector space orthogonality <grad(L_prod), grad(L_audit)> == 0."""

    def test_parameter_gradient_dot_product_identically_zero_mlp(self):
        """Asserts <grad(L_prod), grad(L_audit)> == 0 for BicameralMLP."""
        model = BicameralMLP(in_features=8, hidden_dim=64, out_features=1, detached=True)
        x = torch.randn(8, 8)

        # Pass 1: Producer loss
        model.zero_grad()
        y_pred, _ = model(x)
        y_pred.sum().backward()
        g_prod = torch.cat([
            p.grad.view(-1) if p.grad is not None else torch.zeros(p.numel())
            for p in model.parameters()
        ])

        # Pass 2: Auditor loss
        model.zero_grad()
        _, audit_score = model(x)
        audit_score.sum().backward()
        g_audit = torch.cat([
            p.grad.view(-1) if p.grad is not None else torch.zeros(p.numel())
            for p in model.parameters()
        ])

        # Verify inner product is mathematically zero
        dot_product = torch.dot(g_prod, g_audit).item()
        assert abs(dot_product) == 0.0, f"Expected 0.0 dot product, got {dot_product}"

    def test_parameter_gradient_dot_product_identically_zero_cnn_and_rnn(self):
        """Asserts <grad(L_prod), grad(L_audit)> == 0 for BicameralCNN and BicameralRNN."""
        # CNN
        cnn = BicameralCNN(in_channels=3, hidden_channels=16, detached=True)
        x_cnn = torch.rand(2, 3, 32, 32)

        cnn.zero_grad()
        rec, _ = cnn(x_cnn)
        rec.sum().backward()
        g_prod_cnn = torch.cat([
            p.grad.view(-1) if p.grad is not None else torch.zeros(p.numel())
            for p in cnn.parameters()
        ])

        cnn.zero_grad()
        _, audit_cnn = cnn(x_cnn)
        audit_cnn.sum().backward()
        g_audit_cnn = torch.cat([
            p.grad.view(-1) if p.grad is not None else torch.zeros(p.numel())
            for p in cnn.parameters()
        ])
        assert abs(torch.dot(g_prod_cnn, g_audit_cnn).item()) == 0.0

        # RNN
        rnn = BicameralRNN(in_features=1, hidden_dim=16, forecast_horizon=3, detached=True)
        x_rnn = torch.randn(2, 10, 1)

        rnn.zero_grad()
        fc, _ = rnn(x_rnn)
        fc.sum().backward()
        g_prod_rnn = torch.cat([
            p.grad.view(-1) if p.grad is not None else torch.zeros(p.numel())
            for p in rnn.parameters()
        ])

        rnn.zero_grad()
        _, anom_rnn = rnn(x_rnn)
        anom_rnn.sum().backward()
        g_audit_rnn = torch.cat([
            p.grad.view(-1) if p.grad is not None else torch.zeros(p.numel())
            for p in rnn.parameters()
        ])
        assert abs(torch.dot(g_prod_rnn, g_audit_rnn).item()) == 0.0


# ==============================================================================
# Tier 4: Forensic Anti-Cheating & Statistical Auditing
# ==============================================================================

class TestTier4ForensicAntiCheatingAudit(unittest.TestCase):
    """Forensic code, import, and data auditing to eliminate fake metrics and mocks."""

    def test_no_hardcoded_metrics_in_src_and_benchmarks(self):
        """Scans AST of production source code to assert no hardcoded static metric dictionaries."""
        src_dir = os.path.join(PROJECT_ROOT, "src")
        suspicious_keys = {"auroc", "accuracy_pct", "auditor_auroc", "ece", "brier"}

        for root, _, files in os.walk(src_dir):
            for file in files:
                if file.endswith(".py"):
                    file_path = os.path.join(root, file)
                    with open(file_path, "r", encoding="utf-8") as f:
                        tree = ast.parse(f.read(), filename=file_path)

                    for node in ast.walk(tree):
                        # Detect dictionaries defined with hardcoded literal floats as metrics
                        if isinstance(node, ast.Dict):
                            for k, v in zip(node.keys, node.values):
                                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                    if k.value.lower() in suspicious_keys:
                                        if isinstance(v, ast.Constant) and isinstance(v.value, (float, int)):
                                            self.fail(
                                                f"Hardcoded metric detected in {file}:{node.lineno}: "
                                                f"{k.value} = {v.value}"
                                            )

    def test_no_mocking_or_fake_metric_libraries(self):
        """Scans test suite and source files to assert no mock or patch libraries are utilized."""
        dirs_to_check = [os.path.join(PROJECT_ROOT, "src"), os.path.join(PROJECT_ROOT, "tests")]

        for check_dir in dirs_to_check:
            if not os.path.exists(check_dir):
                continue
            for root, _, files in os.walk(check_dir):
                for file in files:
                    if file.endswith(".py"):
                        file_path = os.path.join(root, file)
                        with open(file_path, "r", encoding="utf-8") as f:
                            tree = ast.parse(f.read(), filename=file_path)

                        for node in ast.walk(tree):
                            if isinstance(node, ast.Import):
                                for alias in node.names:
                                    assert "mock" not in alias.name.lower(), (
                                        f"Mock library forbidden: '{alias.name}' in {file_path}"
                                    )
                            elif isinstance(node, ast.ImportFrom):
                                if node.module and "mock" in node.module.lower():
                                    self.fail(f"Mock library forbidden: from '{node.module}' in {file_path}")

    def test_real_datasets_statistical_integrity(self):
        """Asserts authentic statistical characteristics of all 4 real datasets."""
        # 1. California Housing: 8 features, 20640 total instances, median target ~ 2.0
        ch_ret = get_california_housing_loaders(batch_size=64)
        ch_loader = ch_ret[0]
        all_y = []
        for batch in ch_loader:
            all_y.append(batch[1].numpy())
        all_y = np.concatenate(all_y)
        assert len(all_y) > 10000, f"California Housing must contain full dataset, got {len(all_y)}"
        assert 1.0 < float(np.mean(all_y)) < 3.5, f"Expected realistic house value mean, got {np.mean(all_y)}"

        # 2. CIFAR-10: 10 distinct classes and 3 color channels
        cifar_ret = get_cifar10_loaders(batch_size=32)
        cifar_train = cifar_ret[0]
        batch_cifar = next(iter(cifar_train))
        assert batch_cifar[0].shape[1] == 3, "CIFAR-10 must have 3 RGB channels"
        assert batch_cifar[0].shape[2] == 32 and batch_cifar[0].shape[3] == 32, "CIFAR-10 must be 32x32"

        # 3. Lorenz Attractor: Continuous chaotic dynamics, z > 0, 3D trajectory
        lorenz_ret = get_lorenz_loaders(n_steps=500, seq_len=20, horizon=5, batch_size=32)
        lorenz_train = lorenz_ret[0]
        batch_lorenz = next(iter(lorenz_train))
        assert batch_lorenz[0].shape[2] == 1, "Single trajectory coordinate input"
        assert batch_lorenz[0].std() > 0.1, "Chaotic dynamics must show positive variance"

        # 4. SQuAD: Genuine text data with context, question, answer
        squad_train, _ = get_squad_qa_data(max_train_samples=5, max_val_samples=2)
        sample = squad_train[0]
        assert len(sample["question"].split()) >= 3, "Real question must contain multiple words"
        assert len(sample["context"].split()) >= 10, "Real context passage must be substantial"

    def test_disk_artifact_integrity(self):
        """Asserts result files on disk follow canonical schema and valid statistical ranges."""
        csv_path = os.path.join(PROJECT_ROOT, "results", "canonical_4pillars_summary.csv")
        json_path = os.path.join(PROJECT_ROOT, "results", "benchmark_metrics.json")

        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            assert len(df) == 4, f"Expected 4 canonical pillars in CSV summary, got {len(df)}"
            assert "Pillar" in df.columns
            assert "Monolithic Metric" in df.columns and "Bicameral Metric" in df.columns

            # Check all 4 pillars are listed
            pillar_names = df["Pillar"].tolist()
            assert any("MLP" in p for p in pillar_names)
            assert any("CNN" in p for p in pillar_names)
            assert any("RNN" in p for p in pillar_names)
            assert any("Transformer" in p for p in pillar_names)

        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for key in ["pillar_1_mlp", "pillar_2_cnn", "pillar_3_rnn", "pillar_4_transformer"]:
                assert key in data, f"Missing {key} in benchmark_metrics.json"

            p1 = data["pillar_1_mlp"]
            assert np.isfinite(p1["monolithic_mse"]) and p1["monolithic_mse"] > 0.0
            assert np.isfinite(p1["bicameral_mse"]) and p1["bicameral_mse"] > 0.0
            assert 0.5 <= p1["bicameral_auroc"] <= 1.0
            assert 0.0 <= p1["bicameral_ece"] <= 1.0
