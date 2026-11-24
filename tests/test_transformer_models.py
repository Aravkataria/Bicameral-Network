"""
================================================================================
Unit Tests: Attentional Transformer Architectures & Baselines (Pillar 4)
================================================================================
Verifies structural invariants, forward passes, parameter accounting, and
gradient firewall isolation across BicameralTransformer and all 3 baselines:
  1. MonolithicTransformer (Echo Critic)
  2. LinearProbeTransformer (SAPLMA)
  3. DualModelExternalCritic (2x Full Models)
  4. BicameralTransformer (Depth-Bifurcated LM)
================================================================================
"""

import copy
import pytest
import torch
import torch.nn as nn
from tests.helpers import get_shared_smollm_model
from src.transformer_bicameral import (
    BicameralTransformer,
    MonolithicTransformer,
    LinearProbeTransformer,
    DualModelExternalCritic,
    TransformerModelOutput,
)


class TestBicameralTransformer:
    """Unit tests for the Bicameral-LM architecture."""

    def test_forward_chamber_passes_and_output_shapes(self):
        """Verifies forward passes of Chamber 1 and Chamber 2 individually and combined."""
        base = get_shared_smollm_model()
        model = BicameralTransformer(base, split_layer_idx=15, detached=True)
        tokens = torch.randint(0, 1000, (2, 16))

        # Chamber 1
        logits, normed = model.forward_chamber_1(tokens)
        assert logits.shape == (2, 16, 49152)
        assert normed.shape == (2, 16, 576)
        assert torch.isfinite(logits).all()

        # Chamber 2
        scores = model.forward_chamber_2(tokens)
        assert scores.shape == (2, 1)
        assert torch.isfinite(scores).all()
        assert (scores >= 0.0).all() and (scores <= 1.0).all()

        # Unified forward pass in eval mode (deterministic, disables dropout)
        model.eval()
        with torch.no_grad():
            scores_eval = model.forward_chamber_2(tokens)
            out_eval = model(tokens)
        assert isinstance(out_eval, TransformerModelOutput)
        assert torch.equal(out_eval.audit, scores_eval)

    def test_return_dict_contract(self):
        """Verifies return_dict=True produces dict."""
        base = get_shared_smollm_model()
        model = BicameralTransformer(base, split_layer_idx=15)
        tokens = torch.randint(0, 1000, (2, 8))

        out_dict = model(tokens, return_dict=True)
        assert isinstance(out_dict, dict)
        assert "logits" in out_dict and "audit_score" in out_dict

    def test_firewall_isolation_chamber1_receives_zero_gradient(self):
        """Verifies that Chamber 1 layers and LM head receive strictly 0.0 gradient under L_audit."""
        base = get_shared_smollm_model()
        model = BicameralTransformer(base, split_layer_idx=15, detached=True)
        tokens = torch.randint(0, 1000, (2, 16))

        model.zero_grad()
        scores = model.forward_chamber_2(tokens)
        loss = scores.sum()
        loss.backward()

        # Verify Chamber 1 layers receive strictly zero gradient
        for name, p in model.chamber_1_layers.named_parameters():
            if p.grad is not None:
                max_g = p.grad.abs().max().item()
                assert max_g == 0.0, f"Chamber 1 parameter {name} leaked gradient: {max_g}"

        # Verify LM head receives zero gradient
        if model.lm_head.weight.grad is not None:
            max_g = model.lm_head.weight.grad.abs().max().item()
            assert max_g == 0.0, f"LM Head leaked gradient: {max_g}"

        # Verify Chamber 2 received active gradients
        ch2_grads = [p.grad.abs().max().item() for p in model.chamber_2_layers.parameters() if p.grad is not None]
        assert len(ch2_grads) > 0 and max(ch2_grads) > 0.0

    def test_parameter_overhead_minimal(self):
        """Verifies audit head adds < 0.3% parameters to the base model."""
        base = get_shared_smollm_model()
        model = BicameralTransformer(base, split_layer_idx=15)
        counts = model.count_parameters()
        base_params = sum(p.numel() for p in base.parameters())
        audit_head_params = counts["audit_head"]

        overhead_pct = (audit_head_params / base_params) * 100.0
        assert overhead_pct < 0.3, f"Audit head overhead too high: {overhead_pct:.2f}%"


class TestTransformerBaselines:
    """Unit tests for the three comparative Transformer baselines."""

    def test_monolithic_transformer(self):
        """Verifies MonolithicTransformer forward pass and uninsulated gradient backpropagation."""
        base = get_shared_smollm_model()
        mono = MonolithicTransformer(base)
        tokens = torch.randint(0, 1000, (2, 16))

        logits, audit = mono(tokens)
        assert logits.shape == (2, 16, 49152)
        assert audit.shape == (2, 1)

        # Uninsulated backward: audit loss propagates into lower layers
        mono.zero_grad()
        loss = audit.sum()
        loss.backward()

        # Layer 0 must receive gradient in monolithic model
        layer0_grads = [p.grad.abs().max().item() for p in mono.layers[0].parameters() if p.grad is not None]
        assert len(layer0_grads) > 0 and max(layer0_grads) > 0.0, "Monolithic baseline must backpropagate into Layer 0"

    def test_linear_probe_transformer(self):
        """Verifies LinearProbeTransformer freezes base weights and trains only the probe."""
        base = get_shared_smollm_model()
        probe_model = LinearProbeTransformer(base, probe_layer_idx=15)
        tokens = torch.randint(0, 1000, (2, 16))

        logits, audit = probe_model(tokens)
        assert logits.shape == (2, 16, 49152)
        assert audit.shape == (2, 1)

        probe_model.zero_grad()
        loss = audit.sum()
        loss.backward()

        # Base model weights must receive NO gradients
        for p in probe_model.layers[0].parameters():
            assert p.grad is None, "Frozen base model weights must have grad=None"

        # Probe weights must receive gradients
        assert probe_model.probe[0].weight.grad is not None

    def test_dual_model_external_critic(self):
        """Verifies DualModelExternalCritic forward shapes and 2x parameter scale."""
        base1 = get_shared_smollm_model()
        base2 = copy.deepcopy(base1)
        dual = DualModelExternalCritic(producer_model=base1, auditor_model=base2)
        tokens = torch.randint(0, 1000, (2, 16))

        logits, audit = dual(tokens)
        assert logits.shape == (2, 16, 49152)
        assert audit.shape == (2, 1)

        counts = dual.count_parameters()
        assert counts["total"] > 260_000_000, f"Expected >260M parameters for dual model, got {counts['total']}"
