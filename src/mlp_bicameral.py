"""
================================================================================
Pillar 1: Dense MLP (Numeric / Tabular Domain)
================================================================================
Compares Monolithic vs. Bicameral architectures on numeric regression with
outlier / residual risk auditing.
- Monolithic: 6 shared layers backpropagating joint regression and audit losses.
- Bicameral: 3 layers Chamber 1 (Regressor), 3 layers Chamber 2 (Residual Auditor),
  separated by the Digital Corpus Callosum firewall.
================================================================================
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Any, Optional, Union
from .callosum import CorpusCallosumFirewall


class ModelOutput(tuple):
    """
    Dual-head model output tuple supporting both standard 2-tuple unpacking
    `(y_pred, audit_score) = model(x)` and dict-like key access / attributes.
    """
    def __new__(cls, y_pred: torch.Tensor, audit_score: torch.Tensor):
        return super().__new__(cls, (y_pred, audit_score))

    def __init__(self, y_pred: torch.Tensor, audit_score: torch.Tensor):
        self.y_pred = y_pred
        self.audit_score = audit_score
        self.audit_logits = audit_score

    def __getitem__(self, key: Union[int, str]):
        if isinstance(key, str):
            if key == "y_pred":
                return self.y_pred
            elif key in ("audit_logits", "audit_score", "audit"):
                return self.audit_score
            raise KeyError(f"Key '{key}' not found in ModelOutput")
        return super().__getitem__(key)

    def keys(self):
        return ["y_pred", "audit_logits", "audit_score"]


class MonolithicMLP(nn.Module):
    """6-layer Dense Net with shared representation trunk and dual output heads."""
    def __init__(
        self,
        in_features: int = 8,
        hidden_dim: int = 128,
        out_features: int = 1,
        input_dim: Optional[int] = None,
    ):
        super().__init__()
        if input_dim is not None:
            in_features = input_dim
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.out_features = out_features

        self.trunk = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.regressor_head = nn.Linear(hidden_dim, out_features)
        self.auditor_head = nn.Sequential(
            nn.Linear(hidden_dim + out_features, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        x: torch.Tensor,
        return_dict: bool = False,
    ) -> Union[ModelOutput, Dict[str, torch.Tensor]]:
        features = self.trunk(x)
        y_pred = self.regressor_head(features)
        # Joint uninsulated audit pass: gradients flow directly back into trunk
        audit_input = torch.cat([features, y_pred], dim=-1)
        audit_score = self.auditor_head(audit_input)
        if return_dict:
            return {"y_pred": y_pred, "audit_logits": audit_score, "audit_score": audit_score}
        return ModelOutput(y_pred, audit_score)

    def count_parameters(self) -> Dict[str, int]:
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "trunk": sum(p.numel() for p in self.trunk.parameters()),
            "regressor_head": sum(p.numel() for p in self.regressor_head.parameters()),
            "auditor_head": sum(p.numel() for p in self.auditor_head.parameters()),
        }


class BicameralMLP(nn.Module):
    """
    Bicameral 6-layer Dense Net:
      Chamber 1 (Layers 1-3): Producer (Continuous Regression)
      Corpus Callosum: Backward Graph Detachment Firewall
      Chamber 2 (Layers 4-6): Internal Auditor (Residual / Outlier Classification)
    """
    def __init__(
        self,
        in_features: int = 8,
        hidden_dim: int = 128,
        out_features: int = 1,
        detached: bool = True,
        leak_factor: float = 0.0,
        input_dim: Optional[int] = None,
    ):
        super().__init__()
        if input_dim is not None:
            in_features = input_dim
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.out_features = out_features

        # Chamber 1: 3 layers Producer
        self.chamber_1 = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_features)
        )
        # Digital Corpus Callosum
        self.firewall = CorpusCallosumFirewall(detached=detached, leak_factor=leak_factor)
        
        # Chamber 2: 3 layers Auditor
        self.chamber_2 = nn.Sequential(
            nn.Linear(in_features + out_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        x: torch.Tensor,
        return_dict: bool = False,
    ) -> Union[ModelOutput, Dict[str, torch.Tensor]]:
        y_pred = self.chamber_1(x)
        # Callosal barrier: sever gradients from Chamber 2 to Chamber 1
        insulated_payload = self.firewall(y_pred, original_input=x)
        audit_score = self.chamber_2(insulated_payload)
        if return_dict:
            return {"y_pred": y_pred, "audit_logits": audit_score, "audit_score": audit_score}
        return ModelOutput(y_pred, audit_score)

    @property
    def chamber_1_parameters(self):
        return self.chamber_1.parameters()

    @property
    def chamber_2_parameters(self):
        return self.chamber_2.parameters()

    def count_parameters(self) -> Dict[str, int]:
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "chamber_1": sum(p.numel() for p in self.chamber_1.parameters()),
            "chamber_2": sum(p.numel() for p in self.chamber_2.parameters()),
        }
