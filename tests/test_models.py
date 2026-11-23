"""
================================================================================
Unit Tests: MLP Model Architectures & Parameter Accounting (Pillar 1)
================================================================================
Verifies structural invariants, parameter parity formulas, gradient firewall
isolation, and input/output contracts for MonolithicMLP and BicameralMLP.
================================================================================
"""

import pytest
import torch
import torch.nn as nn
from src.mlp_bicameral import MonolithicMLP, BicameralMLP, ModelOutput
from src.common.firewall_check import verify_gradient_firewall


class TestMonolithicMLP:
    """Unit tests for the MonolithicMLP baseline."""

    def test_forward_output_shapes_and_ranges(self):
        """Verifies forward pass output shapes and activation bounds."""
        in_dim = 8
        hidden_dim = 128
        out_dim = 1
        model = MonolithicMLP(in_features=in_dim, hidden_dim=hidden_dim, out_features=out_dim)

        # Batch size 16
        x = torch.randn(16, in_dim)
        y_pred, audit_score = model(x)

        assert y_pred.shape == (16, out_dim)
        assert audit_score.shape == (16, 1)
        assert (audit_score >= 0.0).all() and (audit_score <= 1.0).all()

        # Singleton batch
        x_single = torch.randn(1, in_dim)
        y_single, a_single = model(x_single)
        assert y_single.shape == (1, out_dim)
        assert a_single.shape == (1, 1)

    def test_input_dim_alias(self):
        """Verifies input_dim can be used as an alias for in_features."""
        model = MonolithicMLP(input_dim=10, hidden_dim=64, out_features=2)
        assert model.in_features == 10
        x = torch.randn(4, 10)
        y_pred, audit_score = model(x)
        assert y_pred.shape == (4, 2)

    def test_return_dict_and_model_output(self):
        """Verifies tuple unpacking, dict return, and attribute access."""
        model = MonolithicMLP(in_features=8, hidden_dim=64)
        x = torch.randn(4, 8)

        # Standard 2-tuple unpacking
        y_pred, audit_score = model(x)
        assert isinstance((y_pred, audit_score), tuple)

        # ModelOutput dict-like indexing and attributes
        out = model(x)
        assert isinstance(out, ModelOutput)
        assert torch.equal(out["y_pred"], y_pred)
        assert torch.equal(out["audit_score"], audit_score)
        assert torch.equal(out["audit_logits"], audit_score)
        assert torch.equal(out.y_pred, y_pred)
        assert torch.equal(out.audit_score, audit_score)

        # return_dict=True
        d_out = model(x, return_dict=True)
        assert isinstance(d_out, dict)
        assert "y_pred" in d_out and "audit_logits" in d_out and "audit_score" in d_out
        assert torch.equal(d_out["y_pred"], y_pred)

    def test_parameter_count_75714(self):
        """
        Verifies exact parameter count for MonolithicMLP (W=128):
        P_mono = 4*W^2 + 78*W + 194 = 4*(16384) + 78*(128) + 194 = 75,714
        """
        model = MonolithicMLP(in_features=8, hidden_dim=128, out_features=1)
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params == 75714

        counts = model.count_parameters()
        assert counts["total"] == 75714
        assert counts["trunk"] == 67200
        assert counts["regressor_head"] == 129
        assert counts["auditor_head"] == 8385


class TestBicameralMLP:
    """Unit tests for the BicameralMLP architecture."""

    def test_forward_output_shapes_and_ranges(self):
        """Verifies forward pass output shapes and activation bounds."""
        in_dim = 8
        hidden_dim = 128
        out_dim = 1
        model = BicameralMLP(in_features=in_dim, hidden_dim=hidden_dim, out_features=out_dim)

        # Batch size 16
        x = torch.randn(16, in_dim)
        y_pred, audit_score = model(x)

        assert y_pred.shape == (16, out_dim)
        assert audit_score.shape == (16, 1)
        assert (audit_score >= 0.0).all() and (audit_score <= 1.0).all()

        # Singleton batch
        x_single = torch.randn(1, in_dim)
        y_single, a_single = model(x_single)
        assert y_single.shape == (1, out_dim)
        assert a_single.shape == (1, 1)

    def test_input_dim_alias(self):
        """Verifies input_dim can be used as an alias for in_features."""
        model = BicameralMLP(input_dim=12, hidden_dim=64, out_features=1)
        assert model.in_features == 12
        x = torch.randn(4, 12)
        y_pred, audit_score = model(x)
        assert y_pred.shape == (4, 1)

    def test_return_dict_and_model_output(self):
        """Verifies tuple unpacking, dict return, and attribute access."""
        model = BicameralMLP(in_features=8, hidden_dim=64)
        x = torch.randn(4, 8)

        # Standard 2-tuple unpacking
        y_pred, audit_score = model(x)
        assert isinstance((y_pred, audit_score), tuple)

        # ModelOutput dict-like indexing and attributes
        out = model(x)
        assert isinstance(out, ModelOutput)
        assert torch.equal(out["y_pred"], y_pred)
        assert torch.equal(out["audit_score"], audit_score)
        assert torch.equal(out["audit_logits"], audit_score)
        assert torch.equal(out.y_pred, y_pred)
        assert torch.equal(out.audit_score, audit_score)

        # return_dict=True
        d_out = model(x, return_dict=True)
        assert isinstance(d_out, dict)
        assert "y_pred" in d_out and "audit_logits" in d_out and "audit_score" in d_out
        assert torch.equal(d_out["y_pred"], y_pred)

    def test_parameter_counts_exact(self):
        """
        Verifies exact parameter counts derived from P_bicam(W) = 2*W^2 + 23*W + 2:
          - W = 128 (Iso-width): 35,714
          - W = 185 (Literature approx): 72,707
          - W = 189 (Exact integer parity, +77 vs Monolithic 75,714): 75,791
        """
        # 1. W = 128
        bicam_128 = BicameralMLP(in_features=8, hidden_dim=128, out_features=1)
        assert sum(p.numel() for p in bicam_128.parameters()) == 35714
        counts_128 = bicam_128.count_parameters()
        assert counts_128["total"] == 35714
        assert counts_128["chamber_1"] == 17793
        assert counts_128["chamber_2"] == 17921

        # 2. W = 185
        bicam_185 = BicameralMLP(in_features=8, hidden_dim=185, out_features=1)
        assert sum(p.numel() for p in bicam_185.parameters()) == 72707
        counts_185 = bicam_185.count_parameters()
        assert counts_185["total"] == 72707
        assert counts_185["chamber_1"] == 36261
        assert counts_185["chamber_2"] == 36446

        # 3. W = 189
        bicam_189 = BicameralMLP(in_features=8, hidden_dim=189, out_features=1)
        assert sum(p.numel() for p in bicam_189.parameters()) == 75791
        counts_189 = bicam_189.count_parameters()
        assert counts_189["total"] == 75791
        assert counts_189["chamber_1"] == 37801
        assert counts_189["chamber_2"] == 37990

    def test_chamber_parameters_properties(self):
        """Verifies helper properties for chamber parameter access."""
        model = BicameralMLP(in_features=8, hidden_dim=64)
        ch1_params = list(model.chamber_1_parameters)
        ch2_params = list(model.chamber_2_parameters)

        assert len(ch1_params) == 6  # 3 Linear layers (weight + bias each)
        assert len(ch2_params) == 6  # 3 Linear layers (weight + bias each)


class TestFirewallIsolationAndReverseIsolation:
    """Verifies gradient severance invariants under the firewall verifier."""

    def test_bicameral_firewall_verification_detached(self):
        """Verifies BicameralMLP passes firewall verification with exactly zero grad in Ch1."""
        for width in [128, 185, 189]:
            model = BicameralMLP(in_features=8, hidden_dim=width, out_features=1, detached=True)
            x = torch.randn(16, 8)
            audit_target = torch.randint(0, 2, (16, 1)).float()

            result = verify_gradient_firewall(model, x, audit_target=audit_target)
            assert result["firewall_passed"] is True
            assert result["ch1_max_grad"] == 0.0
            assert result["ch1_grad_norm"] == 0.0
            assert result["ch1_active_params"] == 0
            assert result["ch2_active"] is True

    def test_monolithic_negative_control_fails_firewall(self):
        """Verifies MonolithicMLP fails firewall verification because gradients leak into trunk."""
        model = MonolithicMLP(in_features=8, hidden_dim=128, out_features=1)
        x = torch.randn(16, 8)
        audit_target = torch.randint(0, 2, (16, 1)).float()

        result = verify_gradient_firewall(model, x, audit_target=audit_target)
        assert result["firewall_passed"] is False
        assert result["ch1_max_grad"] > 0.0
        assert result["ch2_active"] is True

    def test_bicameral_leaky_firewall_fails_isolation(self):
        """Verifies that leak_factor > 0 allows gradients into Chamber 1 (failing strict firewall)."""
        model = BicameralMLP(in_features=8, hidden_dim=128, detached=False, leak_factor=0.25)
        x = torch.randn(16, 8)
        audit_target = torch.randint(0, 2, (16, 1)).float()

        result = verify_gradient_firewall(model, x, audit_target=audit_target)
        assert result["firewall_passed"] is False
        assert result["ch1_max_grad"] > 0.0

    def test_reverse_isolation_producer_loss_leaves_chamber2_clean(self):
        """Verifies that gradients from producer loss L_prod do NOT backpropagate into Chamber 2."""
        model = BicameralMLP(in_features=8, hidden_dim=128, out_features=1)
        x = torch.randn(16, 8)
        y_true = torch.randn(16, 1)

        model.zero_grad()
        y_pred, audit_score = model(x)
        loss_prod = nn.MSELoss()(y_pred, y_true)
        loss_prod.backward()

        # Chamber 1 must receive gradients
        ch1_grads = [p.grad.abs().max().item() for p in model.chamber_1.parameters() if p.grad is not None]
        assert len(ch1_grads) > 0 and max(ch1_grads) > 0.0

        # Chamber 2 must receive NO gradients from producer loss
        for name, p in model.chamber_2.named_parameters():
            if p.grad is not None:
                assert p.grad.abs().max().item() == 0.0
