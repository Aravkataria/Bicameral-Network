"""
Unit tests for Digital Corpus Callosum Firewall (src/callosum.py).
"""

import pytest
import torch
import torch.nn as nn
from src.callosum import CorpusCallosumFirewall


def test_firewall_strict_detachment_barrier():
    """
    Verifies that CorpusCallosumFirewall(detached=True) completely severs the autograd
    graph so that Chamber 1 parameters receive zero gradient (or None).
    """
    w1 = nn.Parameter(torch.tensor([2.0, 3.0]))
    w2 = nn.Parameter(torch.tensor([4.0, 5.0]))
    x = torch.tensor([1.0, 1.0])

    # Chamber 1 forward
    h1 = w1 * x

    # Callosal firewall barrier
    fw = CorpusCallosumFirewall(detached=True)
    payload = fw(h1)

    assert payload.requires_grad is False

    # Chamber 2 forward
    audit_out = (payload * w2).sum()
    audit_out.backward()

    # Invariant: Chamber 1 receives None gradient; Chamber 2 receives non-zero gradient
    assert w1.grad is None
    assert w2.grad is not None
    assert torch.allclose(w2.grad, torch.tensor([2.0, 3.0]))


def test_firewall_parametric_leak_scaling():
    """
    Verifies that when 0.0 < leak_factor < 1.0, Chamber 1 gradients are scaled
    by exactly the leak factor lambda.
    """
    for leak in [0.1, 0.25, 0.5, 0.75]:
        w1 = nn.Parameter(torch.tensor([2.0, 3.0]))
        x = torch.tensor([1.0, 1.0])

        h1 = w1 * x
        fw = CorpusCallosumFirewall(leak_factor=leak)
        payload = fw(h1)

        loss = (payload ** 2).sum()
        loss.backward()

        # Analytical gradient: d(loss)/dw1 = 2 * h1 * leak * x = 2 * (w1 * x) * leak * x = 2 * leak * w1
        expected = 2.0 * leak * torch.tensor([2.0, 3.0])
        assert torch.allclose(w1.grad, expected, atol=1e-6), (
            f"Leak factor {leak} failed: expected {expected}, got {w1.grad}"
        )


def test_firewall_leak_factor_zero_and_one():
    """
    Tests boundary conditions leak_factor=0.0 and leak_factor=1.0.
    """
    # leak_factor=0.0 with detached=False: graph stays connected, grad is exact 0.0
    w_zero = nn.Parameter(torch.tensor([2.0, 3.0]))
    fw_zero = CorpusCallosumFirewall(detached=False, leak_factor=0.0)
    payload_zero = fw_zero(w_zero)
    loss_zero = (payload_zero ** 2).sum()
    loss_zero.backward()
    assert w_zero.grad is not None
    assert torch.allclose(w_zero.grad, torch.zeros_like(w_zero.grad))

    # leak_factor=1.0: uninsulated identity gradient
    w_one = nn.Parameter(torch.tensor([2.0, 3.0]))
    fw_one = CorpusCallosumFirewall(leak_factor=1.0)
    payload_one = fw_one(w_one)
    loss_one = (payload_one ** 2).sum()
    loss_one.backward()
    expected_one = 2.0 * torch.tensor([2.0, 3.0])
    assert torch.allclose(w_one.grad, expected_one, atol=1e-6)


def test_firewall_4d_vision_concatenation():
    """
    Verifies that 4D image feature tensors (B, C, H, W) are automatically
    concatenated along the channel dimension (dim=1).
    """
    fw = CorpusCallosumFirewall(detached=True)
    orig_img = torch.randn(4, 3, 32, 32)
    reconstructed = torch.randn(4, 3, 32, 32)

    out = fw(reconstructed, original_input=orig_img)
    # Channel concatenation: 3 + 3 = 6 channels
    assert out.shape == (4, 6, 32, 32)


def test_firewall_2d_and_3d_concatenation():
    """
    Verifies that 2D tabular features and 3D sequence tensors are concatenated
    along the feature dimension (dim=-1).
    """
    fw = CorpusCallosumFirewall(detached=True)

    # 2D Tabular: (B, D)
    x_2d = torch.randn(8, 8)
    y_2d = torch.randn(8, 1)
    out_2d = fw(y_2d, original_input=x_2d)
    assert out_2d.shape == (8, 9)

    # 3D Sequence: (B, L, D)
    x_3d = torch.randn(8, 20, 16)
    y_3d = torch.randn(8, 20, 4)
    out_3d = fw(y_3d, original_input=x_3d)
    assert out_3d.shape == (8, 20, 20)


def test_firewall_explicit_dim_override():
    """
    Verifies explicit concat_dim parameter or dim argument override.
    """
    fw = CorpusCallosumFirewall(concat_dim=0)
    x = torch.randn(4, 5)
    y = torch.randn(4, 5)
    out = fw(y, original_input=x)
    assert out.shape == (8, 5)

    # Overriding via forward argument
    out_dim1 = fw(y, original_input=x, dim=1)
    assert out_dim1.shape == (4, 10)


def test_firewall_shape_mismatch_flattening():
    """
    Verifies that mismatched tensor ranks are flattened to 2D before concatenation.
    """
    fw = CorpusCallosumFirewall(detached=True)
    orig_img = torch.randn(4, 3, 32, 32)  # 4D rank
    scalar_feat = torch.randn(4, 1)       # 2D rank

    out = fw(scalar_feat, original_input=orig_img)
    # Flattened: (4, 3*32*32 + 1) = (4, 3073)
    assert out.shape == (4, 3073)


def test_firewall_invalid_inputs_and_edge_cases():
    """
    Verifies ValueError on invalid leak_factor or missing payload.
    """
    with pytest.raises(ValueError):
        CorpusCallosumFirewall(leak_factor=-0.1)

    with pytest.raises(ValueError):
        CorpusCallosumFirewall(leak_factor=1.5)

    fw = CorpusCallosumFirewall()
    with pytest.raises(ValueError):
        fw()

    # Test backward compatibility keyword chamber1_output
    payload = torch.randn(2, 4)
    out = fw(chamber1_output=payload)
    assert out.shape == (2, 4)

    # Test extra_repr
    assert "detached=True" in fw.extra_repr()
    assert "leak_factor=0.0" in fw.extra_repr()
