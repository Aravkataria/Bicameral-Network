"""
================================================================================
Callosal Gradient Firewall Automated Verification Utility
================================================================================
Provides rigorous, automated opaque-box verification of the Callosal Gradient
Firewall invariant:
  nabla_{theta_1} L_audit == 0.0 identically
  nabla_{theta_2} L_audit != 0.0 (non-vacuous active auditing)
================================================================================
"""

import math
from typing import Any, Callable, Dict, Iterable, Optional, Tuple, Union
import torch
import torch.nn as nn


def verify_gradient_firewall(
    model: nn.Module,
    sample_input: Union[torch.Tensor, Tuple[Any, ...], Dict[str, Any]],
    audit_target: Optional[torch.Tensor] = None,
    loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    chamber_1_params: Optional[Iterable[nn.Parameter]] = None,
    chamber_2_params: Optional[Iterable[nn.Parameter]] = None,
    chamber1_attr: Optional[str] = None,
    chamber2_attr: Optional[str] = None,
    tolerance: float = 1e-7,
) -> Dict[str, Any]:
    """
    Rigorously verifies that backpropagating through the audit loss produces zero
    gradients on all parameters in Chamber 1 (Producer), while producing non-zero
    gradients in Chamber 2 (Auditor).

    Args:
        model: PyTorch nn.Module representing the bicameral (or monolithic) architecture.
        sample_input: Input tensor, tuple, or dict to feed into the model.
        audit_target: Optional ground-truth audit target tensor for loss calculation.
        loss_fn: Optional custom audit loss function. If None and audit_target is provided,
            MSELoss is used; if both are None, sum of audit output is used.
        chamber_1_params: Explicit iterable of Chamber 1 nn.Parameters.
        chamber_2_params: Explicit iterable of Chamber 2 nn.Parameters.
        chamber1_attr: Explicit attribute name on model for Chamber 1.
        chamber2_attr: Explicit attribute name on model for Chamber 2.
        tolerance: Maximum acceptable absolute gradient for Chamber 1 parameters.

    Returns:
        Dict containing:
          - firewall_passed: bool (True if Chamber 1 max grad <= tolerance AND Chamber 2 is active)
          - ch1_max_grad: float (maximum absolute gradient observed across Chamber 1)
          - ch1_grad_norm: float (L2 Frobenius norm of Chamber 1 gradients)
          - ch1_active_params: int (count of Chamber 1 parameters with |grad| > tolerance)
          - ch2_active: bool (True if Chamber 2 received non-zero gradients)
          - ch2_grad_norm: float (L2 norm of Chamber 2 gradients)
          - tolerance: float
    """
    # 1. Discover Chamber 1 parameters
    if chamber_1_params is not None:
        ch1_params = list(chamber_1_params)
    elif chamber1_attr and hasattr(model, chamber1_attr):
        ch1_params = list(getattr(model, chamber1_attr).parameters())
    elif hasattr(model, "get_chamber_1_parameters") and callable(model.get_chamber_1_parameters):
        ch1_params = list(model.get_chamber_1_parameters())
    elif hasattr(model, "chamber_1"):
        ch1_params = list(model.chamber_1.parameters())
    elif hasattr(model, "chamber_1_layers"):
        ch1_params = list(model.chamber_1_layers.parameters())
        if hasattr(model, "chamber_1_norm"):
            ch1_params.extend(list(model.chamber_1_norm.parameters()))
        if hasattr(model, "lm_head"):
            ch1_params.extend(list(model.lm_head.parameters()))
    elif hasattr(model, "chamber_1_gru"):
        ch1_params = list(model.chamber_1_gru.parameters())
        if hasattr(model, "forecast_head"):
            ch1_params.extend(list(model.forecast_head.parameters()))
    else:
        # Generic heuristic by named parameter patterns
        ch1_params = [
            p for name, p in model.named_parameters()
            if any(k in name.lower() for k in ("chamber_1", "ch1", "producer", "regressor"))
        ]

    if not ch1_params:
        # Fallback for monolithic models: check if trunk exists
        if hasattr(model, "trunk"):
            ch1_params = list(model.trunk.parameters())
        elif hasattr(model, "encoder"):
            ch1_params = list(model.encoder.parameters())
        elif hasattr(model, "gru"):
            ch1_params = list(model.gru.parameters())
        else:
            raise ValueError(
                "Could not auto-detect Chamber 1 parameters. Provide chamber_1_params explicitly."
            )

    ch1_set = set(id(p) for p in ch1_params)

    # Ensure at least one Chamber 1 parameter is trainable
    ch1_trainable = [p for p in ch1_params if p.requires_grad]
    if not ch1_trainable:
        raise ValueError(
            "All Chamber 1 parameters have requires_grad=False. "
            "Cannot verify firewall on frozen Chamber 1 parameters."
        )

    # 2. Discover Chamber 2 parameters (for vacuous truth prevention)
    if chamber_2_params is not None:
        ch2_params = list(chamber_2_params)
    elif chamber2_attr and hasattr(model, chamber2_attr):
        ch2_params = list(getattr(model, chamber2_attr).parameters())
    elif hasattr(model, "get_chamber_2_parameters") and callable(model.get_chamber_2_parameters):
        ch2_params = list(model.get_chamber_2_parameters())
    elif hasattr(model, "chamber_2"):
        ch2_params = list(model.chamber_2.parameters())
    elif hasattr(model, "chamber_2_layers"):
        ch2_params = list(model.chamber_2_layers.parameters())
        if hasattr(model, "chamber_2_norm"):
            ch2_params.extend(list(model.chamber_2_norm.parameters()))
        if hasattr(model, "audit_head"):
            ch2_params.extend(list(model.audit_head.parameters()))
    elif hasattr(model, "chamber_2_gru"):
        ch2_params = list(model.chamber_2_gru.parameters())
        if hasattr(model, "anomaly_head"):
            ch2_params.extend(list(model.anomaly_head.parameters()))
    elif hasattr(model, "auditor_head"):
        ch2_params = list(model.auditor_head.parameters())
    elif hasattr(model, "auditor"):
        ch2_params = list(model.auditor.parameters())
    else:
        ch2_params = [
            p for p in model.parameters()
            if id(p) not in ch1_set and p.requires_grad
        ]

    # 3. Clean gradient state before verification and ensure training mode for cuDNN backward
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)

    # 4. Forward pass
    if hasattr(model, "forward_chamber_2") and not isinstance(sample_input, (tuple, list)):
        if isinstance(sample_input, dict):
            audit_output = model.forward_chamber_2(**sample_input)
        else:
            audit_output = model.forward_chamber_2(sample_input)
    elif isinstance(sample_input, dict):
        out = model(**sample_input)
        audit_output = out[1] if isinstance(out, (tuple, list)) else out
    elif isinstance(sample_input, (tuple, list)):
        out = model(*sample_input)
        audit_output = out[1] if isinstance(out, (tuple, list)) else out
    else:
        out = model(sample_input)
        audit_output = out[1] if isinstance(out, (tuple, list)) else out

    # Handle dictionary output
    if isinstance(audit_output, dict):
        target_keys = ("audit", "audit_score", "anomaly", "anomaly_score")
        matched = None
        for k in target_keys:
            if k in audit_output and audit_output[k] is not None:
                matched = audit_output[k]
                break
        if matched is None:
            matched = next(iter(audit_output.values()))
        audit_output = matched

    # 5. Compute audit loss
    if loss_fn is not None and audit_target is not None:
        loss = loss_fn(audit_output, audit_target)
    elif audit_target is not None:
        loss = nn.MSELoss()(audit_output.view(-1), audit_target.view(-1).float())
    else:
        loss = audit_output.sum()

    # 6. Backward pass on audit loss ONLY
    if not loss.requires_grad:
        # Chamber 2 is completely disconnected or frozen
        model.train(was_training)
        return {
            "firewall_passed": False,
            "ch1_max_grad": 0.0,
            "ch1_grad_norm": 0.0,
            "ch1_active_params": 0,
            "ch2_active": False,
            "ch2_grad_norm": 0.0,
            "tolerance": float(tolerance),
        }

    loss.backward()

    # 7. Audit Chamber 1 gradients
    ch1_max_grad = 0.0
    ch1_grad_norm_sq = 0.0
    ch1_active_count = 0

    for p in ch1_params:
        if p.grad is not None:
            max_val = p.grad.abs().max().item()
            ch1_max_grad = max(ch1_max_grad, max_val)
            ch1_grad_norm_sq += p.grad.norm().item() ** 2
            if max_val > tolerance:
                ch1_active_count += 1

    ch1_grad_norm = math.sqrt(ch1_grad_norm_sq)

    # 8. Audit Chamber 2 gradients (vacuous truth prevention)
    ch2_grad_norm_sq = 0.0
    ch2_active = False

    for p in ch2_params:
        if p.grad is not None:
            norm = p.grad.norm().item()
            ch2_grad_norm_sq += norm ** 2
            if norm > tolerance:
                ch2_active = True

    ch2_grad_norm = math.sqrt(ch2_grad_norm_sq)

    firewall_passed = bool((ch1_max_grad <= tolerance) and ch2_active)

    model.train(was_training)

    return {
        "firewall_passed": firewall_passed,
        "ch1_max_grad": float(ch1_max_grad),
        "ch1_grad_norm": float(ch1_grad_norm),
        "ch1_active_params": int(ch1_active_count),
        "ch2_active": bool(ch2_active),
        "ch2_grad_norm": float(ch2_grad_norm),
        "tolerance": float(tolerance),
    }
