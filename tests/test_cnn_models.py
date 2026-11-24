"""
================================================================================
Unit Tests: Spatial CNN Model Architectures & Parameter Accounting (Pillar 2)
================================================================================
Verifies structural invariants, parameter parity formulas, gradient firewall
isolation, and input/output contracts for MonolithicCNN and BicameralCNN.
================================================================================
"""

import pytest
import torch
import torch.nn as nn
from src.cnn_bicameral import MonolithicCNN, BicameralCNN, CNNModelOutput
from src.common.firewall_check import verify_gradient_firewall


class TestMonolithicCNN:
    """Unit tests for the MonolithicCNN baseline."""

    def test_forward_output_shapes_and_ranges(self):
        """Verifies forward pass output shapes and activation bounds."""
        in_c = 3
        hidden_c = 64
        model = MonolithicCNN(in_channels=in_c, hidden_channels=hidden_c)

        # Batch size 4, 32x32 images
        x = torch.rand(4, in_c, 32, 32)
        x_rec, audit_score = model(x)

        assert x_rec.shape == (4, in_c, 32, 32)
        assert audit_score.shape == (4, 1)
        assert (x_rec >= 0.0).all() and (x_rec <= 1.0).all()
        assert (audit_score >= 0.0).all() and (audit_score <= 1.0).all()

        # Singleton batch
        x_single = torch.rand(1, in_c, 32, 32)
        rec_s, audit_s = model(x_single)
        assert rec_s.shape == (1, in_c, 32, 32)
        assert audit_s.shape == (1, 1)

    def test_return_dict_and_model_output(self):
        """Verifies that return_dict=True produces dict and default produces CNNModelOutput."""
        model = MonolithicCNN(in_channels=3, hidden_channels=32)
        x = torch.rand(2, 3, 32, 32)

        # Default tuple/ModelOutput unpacking
        rec, audit = model(x)
        assert isinstance(rec, torch.Tensor)
        assert isinstance(audit, torch.Tensor)

        # Dict-like access on CNNModelOutput
        out = model(x)
        assert isinstance(out, CNNModelOutput)
        assert torch.equal(out["x_rec"], rec)
        assert torch.equal(out["audit_score"], audit)
        assert torch.equal(out.recon, rec)
        assert torch.equal(out.audit, audit)

        # Explicit return_dict=True
        out_dict = model(x, return_dict=True)
        assert isinstance(out_dict, dict)
        assert "x_rec" in out_dict and "audit_score" in out_dict
        assert torch.equal(out_dict["x_rec"], rec)

    def test_parameter_count_134180(self):
        """
        Verifies exact parameter count for MonolithicCNN(hidden_channels=64):
          Encoder (4 conv layers) + Reconstructor (1 conv layer) + Auditor (1 conv + 1 linear).
          Exact parameter count must equal 134,180.
        """
        model = MonolithicCNN(in_channels=3, hidden_channels=64)
        total_p = sum(p.numel() for p in model.parameters())
        assert total_p == 134180
        counts = model.count_parameters()
        assert counts["total"] == 134180
        assert counts["encoder"] == 113088
        assert counts["reconstructor"] == 1731
        assert counts["auditor"] == 19361


class TestBicameralCNN:
    """Unit tests for the BicameralCNN model."""

    def test_forward_output_shapes_and_ranges(self):
        """Verifies forward pass output shapes and activation bounds."""
        in_c = 3
        hidden_c = 64
        model = BicameralCNN(in_channels=in_c, hidden_channels=hidden_c, detached=True)

        x = torch.rand(4, in_c, 32, 32)
        x_rec, audit_score = model(x)

        assert x_rec.shape == (4, in_c, 32, 32)
        assert audit_score.shape == (4, 1)
        assert (x_rec >= 0.0).all() and (x_rec <= 1.0).all()
        assert (audit_score >= 0.0).all() and (audit_score <= 1.0).all()

    def test_return_dict_and_model_output(self):
        """Verifies return_dict contract and CNNModelOutput properties."""
        model = BicameralCNN(in_channels=3, hidden_channels=32, detached=True)
        x = torch.rand(2, 3, 32, 32)

        out = model(x)
        assert isinstance(out, CNNModelOutput)
        assert hasattr(out, "x_rec")
        assert hasattr(out, "recon")
        assert hasattr(out, "audit_score")
        assert hasattr(out, "audit")

        # Dict access
        assert torch.equal(out["x_rec"], out.x_rec)
        assert torch.equal(out["audit_score"], out.audit_score)

        # Explicit return_dict
        out_dict = model(x, return_dict=True)
        assert isinstance(out_dict, dict)
        assert "x_rec" in out_dict and "audit_score" in out_dict

    def test_parameter_counts_exact(self):
        """
        Verifies exact parameter counts:
          - C = 64 (Iso-channel): 81,476 (Ch1: 40,707, Ch2: 40,769)
          - C = 83 (Matched parity): 134,049 (-131 diff vs Monolithic 134,180, -0.09%)
        """
        # 1. Iso-channel C = 64
        bicam_64 = BicameralCNN(in_channels=3, hidden_channels=64, detached=True)
        assert sum(p.numel() for p in bicam_64.parameters()) == 81476
        counts_64 = bicam_64.count_parameters()
        assert counts_64["total"] == 81476
        assert counts_64["chamber_1"] == 40707
        assert counts_64["chamber_2"] == 40769

        # 2. Matched channel C = 83
        bicam_83 = BicameralCNN(in_channels=3, hidden_channels=83, detached=True)
        assert sum(p.numel() for p in bicam_83.parameters()) == 134049
        counts_83 = bicam_83.count_parameters()
        assert counts_83["total"] == 134049
        assert counts_83["chamber_1"] == 66984
        assert counts_83["chamber_2"] == 67065


class TestCNNFirewallIsolationAndReverseIsolation:
    """Rigorous verification of the Digital Corpus Callosum gradient firewall on CNNs."""

    def test_bicameral_firewall_verification_detached(self):
        """Verifies that Chamber 1 receives strictly 0.0 gradient when L_audit is backpropagated."""
        model = BicameralCNN(in_channels=3, hidden_channels=32, detached=True)
        sample_x = torch.rand(4, 3, 32, 32)
        audit_target = torch.ones(4, 1)

        res = verify_gradient_firewall(
            model=model,
            sample_input=sample_x,
            audit_target=audit_target,
            loss_fn=nn.BCELoss(),
        )

        assert res["firewall_passed"] is True, f"Firewall check failed: {res}"
        assert res["ch1_max_grad"] == 0.0
        assert res["ch1_grad_norm"] == 0.0
        assert res["ch1_active_params"] == 0
        assert res["ch2_active"] is True
        assert res["ch2_grad_norm"] > 0.0

    def test_monolithic_negative_control_fails_firewall(self):
        """Verifies that MonolithicCNN fails the firewall check because gradients leak into encoder."""
        model = MonolithicCNN(in_channels=3, hidden_channels=32)
        sample_x = torch.rand(4, 3, 32, 32)
        audit_target = torch.ones(4, 1)

        res = verify_gradient_firewall(
            model=model,
            sample_input=sample_x,
            audit_target=audit_target,
            chamber_1_params=model.encoder.parameters(),
            chamber_2_params=model.auditor.parameters(),
            loss_fn=nn.BCELoss(),
        )

        assert res["firewall_passed"] is False, "Monolithic baseline must FAIL firewall check"
        assert res["ch1_max_grad"] > 0.0, "Monolithic encoder must receive non-zero gradient from auditor"
        assert res["ch1_active_params"] > 0

    def test_bicameral_leaky_firewall_fails_isolation(self):
        """Verifies that a leaky firewall (lambda=0.5) fails strict isolation test."""
        model = BicameralCNN(in_channels=3, hidden_channels=32, detached=False, leak_factor=0.5)
        sample_x = torch.rand(4, 3, 32, 32)
        audit_target = torch.ones(4, 1)

        res = verify_gradient_firewall(
            model=model,
            sample_input=sample_x,
            audit_target=audit_target,
            loss_fn=nn.BCELoss(),
        )

        assert res["firewall_passed"] is False
        assert res["ch1_max_grad"] > 0.0

    def test_reverse_isolation_producer_loss_leaves_chamber2_clean(self):
        """
        Verifies reverse isolation: backpropagating L_rec (Producer loss)
        must leave all Chamber 2 parameters with strictly 0.0 gradient.
        """
        model = BicameralCNN(in_channels=3, hidden_channels=32, detached=True)
        x = torch.rand(4, 3, 32, 32)

        model.zero_grad()
        rec, _ = model(x)
        loss_rec = nn.MSELoss()(rec, x)
        loss_rec.backward()

        # Chamber 1 must receive gradients
        ch1_grads = [p.grad.abs().max().item() for p in model.chamber_1.parameters() if p.grad is not None]
        assert len(ch1_grads) > 0 and max(ch1_grads) > 0.0

        # Chamber 2 must receive strictly zero gradients
        for name, p in model.chamber_2.named_parameters():
            if p.grad is not None:
                max_g = p.grad.abs().max().item()
                assert max_g == 0.0, f"Chamber 2 parameter {name} received non-zero grad: {max_g}"
