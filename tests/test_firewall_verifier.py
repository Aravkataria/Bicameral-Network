"""
Unit tests for Gradient Firewall Automated Verifier (src/common/firewall_check.py).
"""

import pytest
import torch
import torch.nn as nn
from src.mlp_bicameral import BicameralMLP, MonolithicMLP
from src.cnn_bicameral import BicameralCNN, MonolithicCNN
from src.rnn_bicameral import BicameralRNN, MonolithicRNN
from src.callosum import CorpusCallosumFirewall
from src.common.firewall_check import verify_gradient_firewall


def test_verifier_bicameral_mlp_passes():
    """Verifies that BicameralMLP passes firewall verification with exact 0.0 Chamber 1 gradient."""
    model = BicameralMLP(in_features=8, hidden_dim=32, out_features=1, detached=True)
    sample_input = torch.randn(8, 8)
    audit_target = torch.randint(0, 2, (8, 1)).float()

    res = verify_gradient_firewall(model, sample_input, audit_target=audit_target)
    assert res["firewall_passed"] is True
    assert res["ch1_max_grad"] == 0.0
    assert res["ch1_grad_norm"] == 0.0
    assert res["ch1_active_params"] == 0
    assert res["ch2_active"] is True
    assert res["ch2_grad_norm"] > 0.0


def test_verifier_monolithic_mlp_fails():
    """Negative control: MonolithicMLP has no firewall, so audit loss backprops into trunk."""
    model = MonolithicMLP(in_features=8, hidden_dim=32, out_features=1)
    sample_input = torch.randn(8, 8)
    audit_target = torch.randint(0, 2, (8, 1)).float()

    res = verify_gradient_firewall(model, sample_input, audit_target=audit_target)
    assert res["firewall_passed"] is False
    assert res["ch1_max_grad"] > 0.0
    assert res["ch1_active_params"] > 0
    assert res["ch2_active"] is True


def test_verifier_bicameral_cnn_passes():
    """Verifies that BicameralCNN passes firewall verification."""
    model = BicameralCNN(in_channels=3, hidden_channels=16, detached=True)
    sample_input = torch.randn(4, 3, 32, 32)
    audit_target = torch.randint(0, 2, (4, 1)).float()

    res = verify_gradient_firewall(model, sample_input, audit_target=audit_target)
    assert res["firewall_passed"] is True
    assert res["ch1_max_grad"] == 0.0
    assert res["ch2_active"] is True


def test_verifier_monolithic_cnn_fails():
    """Negative control: MonolithicCNN encoder receives audit gradients."""
    model = MonolithicCNN(in_channels=3, hidden_channels=16)
    sample_input = torch.randn(4, 3, 32, 32)
    audit_target = torch.randint(0, 2, (4, 1)).float()

    res = verify_gradient_firewall(model, sample_input, audit_target=audit_target)
    assert res["firewall_passed"] is False
    assert res["ch1_max_grad"] > 0.0


def test_verifier_bicameral_rnn_passes():
    """Verifies that BicameralRNN passes firewall verification."""
    model = BicameralRNN(in_features=1, hidden_dim=16, forecast_horizon=5, detached=True)
    sample_input = torch.randn(4, 25, 1)
    audit_target = torch.randint(0, 2, (4, 1)).float()

    res = verify_gradient_firewall(model, sample_input, audit_target=audit_target)
    assert res["firewall_passed"] is True
    assert res["ch1_max_grad"] == 0.0
    assert res["ch2_active"] is True


def test_verifier_monolithic_rnn_fails():
    """Negative control: MonolithicRNN recurrent trunk receives audit gradients."""
    model = MonolithicRNN(in_features=1, hidden_dim=16, forecast_horizon=5)
    sample_input = torch.randn(4, 25, 1)
    audit_target = torch.randint(0, 2, (4, 1)).float()

    res = verify_gradient_firewall(model, sample_input, audit_target=audit_target)
    assert res["firewall_passed"] is False
    assert res["ch1_max_grad"] > 0.0


def test_verifier_leaky_firewall_fails():
    """Verifies that setting leak_factor > 0 causes the firewall verifier to fail."""
    model = BicameralMLP(in_features=8, hidden_dim=32, out_features=1, detached=True)
    # Turn on leaky ablation mode
    model.firewall.detached = False
    model.firewall.leak_factor = 0.5

    sample_input = torch.randn(8, 8)
    res = verify_gradient_firewall(model, sample_input)
    assert res["firewall_passed"] is False
    assert res["ch1_max_grad"] > 0.0


def test_verifier_vacuous_truth_protection():
    """
    Edge Case 5: If the audit loss function produces zero gradients everywhere,
    ch2_active is False and firewall_passed MUST evaluate to False.
    """
    model = BicameralMLP(in_features=8, hidden_dim=32, out_features=1, detached=True)
    sample_input = torch.randn(8, 8)

    # Trivial zero loss
    def zero_loss_fn(pred, target):
        return torch.tensor(0.0, requires_grad=True)

    res = verify_gradient_firewall(
        model, sample_input, audit_target=torch.zeros(8, 1), loss_fn=zero_loss_fn
    )
    assert res["ch2_active"] is False
    assert res["firewall_passed"] is False


def test_verifier_explicit_parameter_override():
    """Verifies that passing chamber_1_params explicitly works as expected."""
    model = BicameralMLP(in_features=8, hidden_dim=32, out_features=1, detached=True)
    sample_input = torch.randn(4, 8)

    ch1_p = list(model.chamber_1.parameters())
    ch2_p = list(model.chamber_2.parameters())

    res = verify_gradient_firewall(
        model, sample_input, chamber_1_params=ch1_p, chamber_2_params=ch2_p
    )
    assert res["firewall_passed"] is True
    assert res["ch1_max_grad"] == 0.0
    assert res["ch2_active"] is True


def test_verifier_dict_output_model():
    """
    Verifies that models returning dictionaries (e.g. HuggingFace style or multi-head models)
    are handled without ambiguous boolean evaluation crashes, and firewall verification succeeds.
    """
    class DictOutputBicameralModel(nn.Module):
        def __init__(self, in_features=8, hidden_dim=16):
            super().__init__()
            self.chamber_1 = nn.Linear(in_features, hidden_dim)
            self.firewall = CorpusCallosumFirewall(detached=True)
            self.chamber_2 = nn.Linear(hidden_dim, 1)

        def forward(self, x):
            h1 = self.chamber_1(x)
            h2 = self.firewall(h1)
            audit = self.chamber_2(h2)
            return {"prod": h1, "audit": audit}

    # Test dictionary with "audit" key
    model = DictOutputBicameralModel()
    sample_input = torch.randn(4, 8)
    res = verify_gradient_firewall(model, sample_input)
    assert res["firewall_passed"] is True
    assert res["ch1_max_grad"] == 0.0
    assert res["ch2_active"] is True

    # Test dictionary with "audit_score" key
    class DictOutputAuditScoreModel(nn.Module):
        def __init__(self, in_features=8, hidden_dim=16):
            super().__init__()
            self.chamber_1 = nn.Linear(in_features, hidden_dim)
            self.firewall = CorpusCallosumFirewall(detached=True)
            self.chamber_2 = nn.Linear(hidden_dim, 1)

        def forward(self, x):
            h1 = self.chamber_1(x)
            h2 = self.firewall(h1)
            return {"prediction": h1, "audit_score": self.chamber_2(h2)}

    model_score = DictOutputAuditScoreModel()
    res_score = verify_gradient_firewall(model_score, sample_input)
    assert res_score["firewall_passed"] is True
    assert res_score["ch1_max_grad"] == 0.0
    assert res_score["ch2_active"] is True

    # Negative control: uninsulated dict-returning model fails
    class UninsulatedDictModel(nn.Module):
        def __init__(self, in_features=8, hidden_dim=16):
            super().__init__()
            self.chamber_1 = nn.Linear(in_features, hidden_dim)
            self.chamber_2 = nn.Linear(hidden_dim, 1)

        def forward(self, x):
            h1 = self.chamber_1(x)
            audit = self.chamber_2(h1)  # Direct connection, no firewall
            return {"prod": h1, "audit": audit}

    uninsulated_model = UninsulatedDictModel()
    res_uninsulated = verify_gradient_firewall(uninsulated_model, sample_input)
    assert res_uninsulated["firewall_passed"] is False
    assert res_uninsulated["ch1_max_grad"] > 0.0


def test_verifier_frozen_chamber1_raises_error():
    """
    Verifies that if all parameters in Chamber 1 are frozen (requires_grad=False),
    verify_gradient_firewall raises a ValueError to prevent false-positive firewall passes.
    """
    # 1. Monolithic model with frozen trunk/regressor
    mono = MonolithicMLP(in_features=8, hidden_dim=32, out_features=1)
    for name, p in mono.named_parameters():
        if "trunk" in name or "regressor" in name:
            p.requires_grad = False

    sample_input = torch.randn(4, 8)
    with pytest.raises(ValueError, match="All Chamber 1 parameters have requires_grad=False"):
        verify_gradient_firewall(mono, sample_input)

    # 2. Bicameral model with frozen Chamber 1
    bicam = BicameralMLP(in_features=8, hidden_dim=32, out_features=1, detached=True)
    for p in bicam.chamber_1.parameters():
        p.requires_grad = False

    with pytest.raises(ValueError, match="All Chamber 1 parameters have requires_grad=False"):
        verify_gradient_firewall(bicam, sample_input)


def test_verifier_detached_chamber2_loss_fails_cleanly():
    """
    Verifies that if Chamber 2 output is detached or non-differentiable (loss.requires_grad=False),
    verify_gradient_firewall cleanly returns a structured failure dictionary without crashing.
    """
    class DetachedChamber2Model(nn.Module):
        def __init__(self, in_features=8, hidden_dim=16):
            super().__init__()
            self.chamber_1 = nn.Linear(in_features, hidden_dim)
            self.firewall = CorpusCallosumFirewall(detached=True)
            self.chamber_2 = nn.Linear(hidden_dim, 1)

        def forward(self, x):
            h1 = self.chamber_1(x)
            h2 = self.firewall(h1)
            # Auditor output is explicitly detached
            audit = self.chamber_2(h2).detach()
            return h1, audit

    model = DetachedChamber2Model()
    sample_input = torch.randn(4, 8)
    res = verify_gradient_firewall(model, sample_input)

    assert res["firewall_passed"] is False
    assert res["ch2_active"] is False
    assert res["ch1_max_grad"] == 0.0
    assert res["ch1_grad_norm"] == 0.0
    assert res["ch1_active_params"] == 0
    assert res["ch2_grad_norm"] == 0.0

    # Also test case where all Chamber 2 parameters have requires_grad=False
    bicam = BicameralMLP(in_features=8, hidden_dim=32, out_features=1, detached=True)
    for p in bicam.chamber_2.parameters():
        p.requires_grad = False

    res_frozen_ch2 = verify_gradient_firewall(bicam, sample_input)
    assert res_frozen_ch2["firewall_passed"] is False
    assert res_frozen_ch2["ch2_active"] is False
