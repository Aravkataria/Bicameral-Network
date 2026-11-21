"""
================================================================================
Pillar 2: Spatial CNN (Vision Domain)
================================================================================
Compares Monolithic vs. Bicameral architectures on image reconstruction and
perceptual artifact / distortion auditing.
- Monolithic: Shared convolutional trunk backpropagating both reconstruction and audit losses.
- Bicameral: 4 blocks Chamber 1 (Reconstructor), 4 blocks Chamber 2 (Artifact Judge),
  insulated by the Digital Corpus Callosum firewall.
================================================================================
"""

import torch
import torch.nn as nn
from typing import Tuple
from .callosum import CorpusCallosumFirewall


class MonolithicCNN(nn.Module):
    """8-block ConvNet with shared representation trunk and dual output heads."""
    def __init__(self, in_channels: int = 3, hidden_channels: int = 64):
        super().__init__()
        # 6 shared convolutional trunk layers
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
        # Reconstructor head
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

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(x)
        x_rec = self.reconstructor(feat)
        audit_in = torch.cat([feat, x_rec], dim=1)
        audit_score = self.auditor(audit_in)
        return x_rec, audit_score


class BicameralCNN(nn.Module):
    """
    Bicameral 8-block ConvNet:
      Chamber 1 (4 blocks): Producer (Convolutional Image Reconstructor)
      Corpus Callosum: Backward Graph Detachment Firewall
      Chamber 2 (4 blocks): Perceptual Quality / Artifact Auditor
    """
    def __init__(self, in_channels: int = 3, hidden_channels: int = 64, detached: bool = True):
        super().__init__()
        # Chamber 1: 4 conv blocks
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
        # Digital Corpus Callosum
        self.firewall = CorpusCallosumFirewall(detached=detached)
        
        # Chamber 2: 4 conv blocks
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

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_rec = self.chamber_1(x)
        # Detach reconstructed candidate across callosal firewall
        if self.firewall.detached:
            x_rec_detached = x_rec.detach()
        else:
            x_rec_detached = x_rec
        audit_in = torch.cat([x, x_rec_detached], dim=1)
        audit_score = self.chamber_2(audit_in)
        return x_rec, audit_score
