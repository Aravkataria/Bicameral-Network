"""
================================================================================
Digital Corpus Callosum Firewall Module
================================================================================
Enforces structural depth insulation between the Generative (Chamber 1) and
Auditing (Chamber 2) hemispheres across all neural network architectures.

Mathematical Invariants:
  1. Strict Detachment (detached=True or leak_factor=0.0):
     grad(L_audit) wrt Chamber 1 parameters == 0.0 identically.
     <grad_Theta L_prod, grad_Theta L_audit> == 0.0 (orthogonality).
  2. Parametric Leak (0.0 < leak_factor < 1.0):
     grad(L_audit) wrt Chamber 1 == leak_factor * grad(L_audit_uninsulated)
  3. Fully Permeable (leak_factor=1.0 and detached=False):
     Equivalent to monolithic uninsulated dual-head architecture.
================================================================================
"""

from typing import Optional
import torch
import torch.nn as nn


class CorpusCallosumFirewall(nn.Module):
    """
    The Digital Corpus Callosum interface connecting Chamber 1 to Chamber 2.

    Routes activations from Chamber 1 to Chamber 2 with configurable backward
    gradient detachment and dimension-aware lateral input concatenation.

    Attributes:
        detached (bool): If True, severs the backward autograd computation graph,
            ensuring grad(L_audit) wrt Chamber 1 parameters is identically zero.
        leak_factor (float): If in (0.0, 1.0), smoothly scales backward gradients
            leaking from Chamber 2 into Chamber 1 for parametric ablation studies.
        concat_dim (Optional[int]): Explicit concatenation dimension. If None,
            automatically detected based on tensor rank.
    """

    def __init__(
        self,
        detached: bool = True,
        leak_factor: float = 0.0,
        concat_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if not (0.0 <= float(leak_factor) <= 1.0):
            raise ValueError(f"leak_factor must be in [0.0, 1.0], got {leak_factor}")
        self.leak_factor = float(leak_factor)
        self.concat_dim = concat_dim
        # If leak_factor > 0.0, automatically enable leaky mode unless leak_factor == 0.0
        self.detached = detached if self.leak_factor == 0.0 else False

    def forward(
        self,
        payload: Optional[torch.Tensor] = None,
        original_input: Optional[torch.Tensor] = None,
        dim: Optional[int] = None,
        chamber1_output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Routes the producer output into the auditor chamber with gradient control
        and optional lateralization with original inputs.

        Args:
            payload: Tensor output or intermediate features from Chamber 1.
            original_input: Optional initial input or prompt tensor [x || y_hat].
            dim: Optional concatenation dimension override.
            chamber1_output: Backward compatibility alias for payload.

        Returns:
            torch.Tensor: Insulated payload ready for Chamber 2 consumption.
        """
        h = payload if payload is not None else chamber1_output
        if h is None:
            raise ValueError("Must provide either 'payload' or 'chamber1_output' to CorpusCallosumFirewall.")

        # Gradient firewall enforcement
        if self.detached:
            insulated = h.detach()
        elif self.leak_factor <= 0.0:
            # Autograd graph connected, but gradient multiplied by exact zero
            insulated = h.detach() + 0.0 * h
        elif self.leak_factor >= 1.0:
            insulated = h
        else:
            # Leaky parametric autograd graph: d(insulated)/d(h) = leak_factor * I
            insulated = (1.0 - self.leak_factor) * h.detach() + self.leak_factor * h

        # If no input to lateralize, return insulated representation directly
        if original_input is None:
            return insulated

        # Determine concatenation dimension
        target_dim = dim if dim is not None else self.concat_dim

        if target_dim is not None:
            return torch.cat([original_input, insulated], dim=target_dim)

        if insulated.dim() == 4 and original_input.dim() == 4:
            # 4D Vision tensors (B, C, H, W): concatenate along channel dimension (dim=1)
            return torch.cat([original_input, insulated], dim=1)
        elif insulated.dim() == original_input.dim():
            # 2D (B, D) or 3D (B, L, D): concatenate along feature dimension (dim=-1)
            return torch.cat([original_input, insulated], dim=-1)
        else:
            # Dimension rank mismatch: flatten to 2D [B, -1] and concatenate
            flat_input = original_input.reshape(original_input.size(0), -1)
            flat_insulated = insulated.reshape(insulated.size(0), -1)
            return torch.cat([flat_input, flat_insulated], dim=-1)

    def extra_repr(self) -> str:
        return f"detached={self.detached}, leak_factor={self.leak_factor}, concat_dim={self.concat_dim}"
