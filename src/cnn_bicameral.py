"""
================================================================================
Pillar 2: Spatial CNN (Vision Domain)
================================================================================
Compares Monolithic vs. Bicameral architectures on image reconstruction and
perceptual artifact / distortion auditing (CIFAR-10).
- Monolithic: Shared convolutional trunk backpropagating both reconstruction and audit losses.
- Bicameral: 4 blocks Chamber 1 (Reconstructor), 4 blocks Chamber 2 (Artifact Judge),
  insulated by the Digital Corpus Callosum firewall.
================================================================================
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Any, Optional, Union
from .callosum import CorpusCallosumFirewall


class CNNModelOutput(tuple):
    """
    Dual-head model output tuple supporting both standard 2-tuple unpacking
    `(x_rec, audit_score) = model(x)` and dict-like key access / attributes.
    """
    def __new__(cls, x_rec: torch.Tensor, audit_score: torch.Tensor):
        return super().__new__(cls, (x_rec, audit_score))

    def __init__(self, x_rec: torch.Tensor, audit_score: torch.Tensor):
        self.x_rec = x_rec
        self.recon = x_rec
        self.y_pred = x_rec
        self.audit_score = audit_score
        self.audit_logits = audit_score
        self.audit = audit_score

    def __getitem__(self, key: Union[int, str]):
        if isinstance(key, str):
            if key in ("x_rec", "recon", "y_pred", "reconstruction"):
                return self.x_rec
            elif key in ("audit_logits", "audit_score", "audit", "anomaly_score"):
                return self.audit_score
            raise KeyError(f"Key '{key}' not found in CNNModelOutput")
        return super().__getitem__(key)

    def keys(self):
        return ["x_rec", "audit_score"]


class MonolithicCNN(nn.Module):
    """8-block ConvNet with shared representation trunk and dual output heads."""
    def __init__(self, in_channels: int = 3, hidden_channels: int = 64):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels

        # 4 shared convolutional trunk layers
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
        )
        # Reconstructor head (2 layers)
        self.reconstructor = nn.Sequential(
            nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        # Uninsulated perceptual audit head: gradients bleed directly into encoder
        self.auditor = nn.Sequential(
            nn.Conv2d(hidden_channels + in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor, return_dict: bool = False) -> Union[CNNModelOutput, Dict[str, torch.Tensor]]:
        feat = self.encoder(x)
        x_rec = self.reconstructor(feat)
        audit_in = torch.cat([feat, x_rec], dim=1)
        audit_score = self.auditor(audit_in)
        out = CNNModelOutput(x_rec, audit_score)
        if return_dict:
            return {"x_rec": x_rec, "audit_score": audit_score}
        return out

    def count_parameters(self) -> Dict[str, int]:
        """Returns detailed parameter counts by sub-module."""
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        rec_params = sum(p.numel() for p in self.reconstructor.parameters())
        audit_params = sum(p.numel() for p in self.auditor.parameters())
        total_params = sum(p.numel() for p in self.parameters())
        return {
            "total": total_params,
            "encoder": encoder_params,
            "reconstructor": rec_params,
            "auditor": audit_params,
        }


class BicameralCNN(nn.Module):
    """
    Bicameral 8-block ConvNet:
      Chamber 1 (4 blocks): Producer (Convolutional Image Reconstructor)
      Corpus Callosum: Backward Graph Detachment Firewall (routes [x || firewall(x_rec)])
      Chamber 2 (4 blocks): Perceptual Quality / Artifact Auditor
    """
    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 64,
        detached: bool = True,
        leak_factor: float = 0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels

        # Chamber 1: Producer (Reconstructor conv blocks)
        self.chamber_1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        # Digital Corpus Callosum Firewall
        self.firewall = CorpusCallosumFirewall(detached=detached, leak_factor=leak_factor)

        # Chamber 2: Auditor (Perceptual artifact detector)
        # Input has in_channels * 2 (original image x concatenated with insulated candidate x_rec)
        self.chamber_2 = nn.Sequential(
            nn.Conv2d(in_channels * 2, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(hidden_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor, return_dict: bool = False) -> Union[CNNModelOutput, Dict[str, torch.Tensor]]:
        x_rec = self.chamber_1(x)
        # Pass reconstructed image through CorpusCallosumFirewall with lateral input concatenation
        # Routes [x || firewall(x_rec)] into Chamber 2
        audit_in = self.firewall(payload=x_rec, original_input=x)
        audit_score = self.chamber_2(audit_in)
        out = CNNModelOutput(x_rec, audit_score)
        if return_dict:
            return {"x_rec": x_rec, "audit_score": audit_score}
        return out

    @property
    def chamber_1_parameters(self):
        """Iterator over parameters belonging to Chamber 1 (Producer)."""
        return self.chamber_1.parameters()

    @property
    def chamber_2_parameters(self):
        """Iterator over parameters belonging to Chamber 2 (Auditor)."""
        return self.chamber_2.parameters()

    def count_parameters(self) -> Dict[str, int]:
        """Returns detailed parameter counts by chamber."""
        ch1 = sum(p.numel() for p in self.chamber_1.parameters())
        ch2 = sum(p.numel() for p in self.chamber_2.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {
            "total": total,
            "chamber_1": ch1,
            "chamber_2": ch2,
        }
