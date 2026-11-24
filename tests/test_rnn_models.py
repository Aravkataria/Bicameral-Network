"""
================================================================================
Unit Tests: Sequential RNN Model Architectures & Parameter Accounting (Pillar 3)
================================================================================
Verifies structural invariants, parameter parity formulas, gradient firewall
isolation, and input/output contracts for MonolithicRNN and BicameralRNN.
================================================================================
"""

import pytest
import torch
import torch.nn as nn
from src.rnn_bicameral import MonolithicRNN, BicameralRNN, RNNModelOutput
from src.common.firewall_check import verify_gradient_firewall


class TestMonolithicRNN:
    """Unit tests for the MonolithicRNN baseline."""

    def test_forward_output_shapes_and_ranges(self):
        """Verifies forward pass output shapes and activation bounds."""
        in_f = 1
        h_dim = 64
        horizon = 5
        model = MonolithicRNN(in_features=in_f, hidden_dim=h_dim, forecast_horizon=horizon, num_layers=4)

        # Batch size 4, sequence length 25
        x = torch.randn(4, 25, in_f)
        forecast, anomaly = model(x)

        assert forecast.shape == (4, horizon)
        assert anomaly.shape == (4, 1)
        assert torch.isfinite(forecast).all()
        assert (anomaly >= 0.0).all() and (anomaly <= 1.0).all()

        # Singleton batch
        x_single = torch.randn(1, 15, in_f)
        fc_s, anom_s = model(x_single)
        assert fc_s.shape == (1, horizon)
        assert anom_s.shape == (1, 1)

    def test_return_dict_and_model_output(self):
        """Verifies return_dict=True produces dict and default produces RNNModelOutput."""
        model = MonolithicRNN(in_features=1, hidden_dim=32, forecast_horizon=5)
        x = torch.randn(2, 20, 1)

        # Default tuple/ModelOutput unpacking
        fc, anom = model(x)
        assert isinstance(fc, torch.Tensor)
        assert isinstance(anom, torch.Tensor)

        # Dict-like access on RNNModelOutput
        out = model(x)
        assert isinstance(out, RNNModelOutput)
        assert torch.equal(out["forecast"], fc)
        assert torch.equal(out["anomaly_score"], anom)
        assert torch.equal(out.forecast, fc)
        assert torch.equal(out.audit, anom)

        # Explicit return_dict=True
        out_dict = model(x, return_dict=True)
        assert isinstance(out_dict, dict)
        assert "forecast" in out_dict and "anomaly_score" in out_dict
        assert torch.equal(out_dict["forecast"], fc)

    def test_parameter_count_90342(self):
        """
        Verifies exact parameter count for MonolithicRNN(hidden_dim=64, num_layers=4, horizon=5):
          GRU (4 layers): 87,744
          Forecast head: 325
          Auditor head: 2,273
          Total: 90,342.
        """
        model = MonolithicRNN(in_features=1, hidden_dim=64, forecast_horizon=5, num_layers=4)
        total_p = sum(p.numel() for p in model.parameters())
        assert total_p == 90342
        counts = model.count_parameters()
        assert counts["total"] == 90342
        assert counts["gru"] == 87744
        assert counts["forecast_head"] == 325
        assert counts["auditor_head"] == 2273


class TestBicameralRNN:
    """Unit tests for the BicameralRNN model."""

    def test_forward_output_shapes_and_ranges(self):
        """Verifies forward pass output shapes and activation bounds."""
        model = BicameralRNN(in_features=1, hidden_dim=64, forecast_horizon=5, num_layers=2, detached=True)
        x = torch.randn(4, 25, 1)
        forecast, anomaly = model(x)

        assert forecast.shape == (4, 5)
        assert anomaly.shape == (4, 1)
        assert torch.isfinite(forecast).all()
        assert (anomaly >= 0.0).all() and (anomaly <= 1.0).all()

    def test_return_dict_and_model_output(self):
        """Verifies that return_dict=True produces dict and default produces RNNModelOutput."""
        model = BicameralRNN(in_features=1, hidden_dim=32, forecast_horizon=5)
        x = torch.randn(2, 20, 1)

        fc, anom = model(x)
        assert isinstance(fc, torch.Tensor)
        assert isinstance(anom, torch.Tensor)

        out = model(x)
        assert isinstance(out, RNNModelOutput)
        assert torch.equal(out["forecast"], fc)
        assert torch.equal(out["anomaly_score"], anom)

        out_dict = model(x, return_dict=True)
        assert isinstance(out_dict, dict)
        assert "forecast" in out_dict and "anomaly_score" in out_dict

    def test_parameter_counts_exact(self):
        """
        Verifies exact parameter counts:
          - H = 64 (Iso-Width): 78,246 (Ch1: 38,149, Ch2: 40,097)
          - H = 69 (Matched parity): 90,551 (+209 diff vs Monolithic 90,342, +0.23%)
        """
        # 1. Iso-Width H = 64
        bicam_64 = BicameralRNN(in_features=1, hidden_dim=64, forecast_horizon=5, num_layers=2, detached=True)
        assert sum(p.numel() for p in bicam_64.parameters()) == 78246
        counts_64 = bicam_64.count_parameters()
        assert counts_64["total"] == 78246
        assert counts_64["chamber_1"] == 38149
        assert counts_64["chamber_2"] == 40097

        # 2. Matched Width H = 69
        bicam_69 = BicameralRNN(in_features=1, hidden_dim=69, forecast_horizon=5, num_layers=2, detached=True)
        assert sum(p.numel() for p in bicam_69.parameters()) == 90551
        counts_69 = bicam_69.count_parameters()
        assert counts_69["total"] == 90551
        assert counts_69["chamber_1"] == 44234
        assert counts_69["chamber_2"] == 46317


class TestRNNFirewallIsolationAndReverseIsolation:
    """Rigorous verification of the Digital Corpus Callosum gradient firewall on RNNs."""

    def test_bicameral_firewall_verification_detached(self):
        """Verifies that Chamber 1 receives strictly 0.0 gradient when L_audit is backpropagated."""
        model = BicameralRNN(in_features=1, hidden_dim=32, forecast_horizon=5, num_layers=2, detached=True)
        sample_x = torch.randn(4, 25, 1)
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
        assert res["ch2_active"] is True

    def test_monolithic_negative_control_fails_firewall(self):
        """Negative control: Monolithic recurrent trunk receives audit gradients."""
        model = MonolithicRNN(in_features=1, hidden_dim=32, forecast_horizon=5, num_layers=4)
        sample_x = torch.randn(4, 25, 1)
        audit_target = torch.ones(4, 1)

        res = verify_gradient_firewall(
            model=model,
            sample_input=sample_x,
            audit_target=audit_target,
            loss_fn=nn.BCELoss(),
        )

        assert res["firewall_passed"] is False, "Monolithic baseline must fail firewall check"
        assert res["ch1_max_grad"] > 0.0

    def test_bicameral_leaky_firewall_fails_isolation(self):
        """Verifies that a leaky firewall transmits gradients into Chamber 1."""
        model = BicameralRNN(
            in_features=1, hidden_dim=32, forecast_horizon=5, num_layers=2, detached=False, leak_factor=0.5
        )
        sample_x = torch.randn(4, 25, 1)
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
        """Verifies reverse isolation: L_prod updates Chamber 1 but produces zero gradients in Chamber 2."""
        model = BicameralRNN(in_features=1, hidden_dim=32, forecast_horizon=5, num_layers=2, detached=True)
        model.zero_grad()

        x = torch.randn(4, 25, 1)
        target_forecast = torch.randn(4, 5)

        forecast, _ = model(x)
        loss_prod = nn.MSELoss()(forecast, target_forecast)
        loss_prod.backward()

        # Chamber 1 must receive gradients
        ch1_grads = [p.grad for p in model.chamber_1_parameters if p.grad is not None]
        assert len(ch1_grads) > 0
        ch1_max_grad = max(g.abs().max().item() for g in ch1_grads)
        assert ch1_max_grad > 0.0

        # Chamber 2 must receive strictly ZERO gradients
        ch2_grads = [p.grad for p in model.chamber_2_parameters if p.grad is not None]
        assert len(ch2_grads) == 0, f"Chamber 2 received unexpected gradients under L_prod: {ch2_grads}"
