"""
================================================================================
Pillar 3: Sequential RNN / GRU (Temporal Domain)
================================================================================
Compares Monolithic vs. Bicameral architectures on chaotic time-series
forecasting and dynamic instability / anomaly auditing.
- Monolithic: 4 shared GRU layers with joint trajectory loss and anomaly audit loss.
- Bicameral: 2 layers Chamber 1 (Trajectory Forecaster), 2 layers Chamber 2 (Anomaly Auditor),
  separated by the Digital Corpus Callosum firewall.
================================================================================
"""

import torch
import torch.nn as nn
from typing import Tuple
from .callosum import CorpusCallosumFirewall


class MonolithicRNN(nn.Module):
    """4-layer GRU with shared temporal trunk and dual output heads."""
    def __init__(self, in_features: int = 1, hidden_dim: int = 64, forecast_horizon: int = 5):
        super().__init__()
        self.forecast_horizon = forecast_horizon
        self.gru = nn.GRU(in_features, hidden_dim, num_layers=3, batch_first=True)
        self.forecast_head = nn.Linear(hidden_dim, forecast_horizon)
        # Uninsulated anomaly head
        self.auditor_head = nn.Sequential(
            nn.Linear(hidden_dim + forecast_horizon, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out, h_n = self.gru(x)
        last_hidden = out[:, -1, :]  # [batch, hidden_dim]
        forecast = self.forecast_head(last_hidden)  # [batch, horizon]
        # Uninsulated backward gradient flow into recurrent trunk
        audit_in = torch.cat([last_hidden, forecast], dim=-1)
        anomaly_score = self.auditor_head(audit_in)
        return forecast, anomaly_score


class BicameralRNN(nn.Module):
    """
    Bicameral 4-layer GRU:
      Chamber 1 (2 layers): Producer (Autoregressive Trajectory Forecaster)
      Corpus Callosum: Backward Graph Detachment Firewall
      Chamber 2 (2 layers): Dynamic Anomaly / Divergence Auditor
    """
    def __init__(self, in_features: int = 1, hidden_dim: int = 64, forecast_horizon: int = 5, detached: bool = True):
        super().__init__()
        self.forecast_horizon = forecast_horizon
        # Chamber 1: 2-layer Forecaster GRU
        self.chamber_1_gru = nn.GRU(in_features, hidden_dim, num_layers=2, batch_first=True)
        self.forecast_head = nn.Linear(hidden_dim, forecast_horizon)
        
        # Digital Corpus Callosum
        self.firewall = CorpusCallosumFirewall(detached=detached)
        
        # Chamber 2: 2-layer Auditor GRU
        self.chamber_2_gru = nn.GRU(in_features, hidden_dim, num_layers=2, batch_first=True)
        self.anomaly_head = nn.Sequential(
            nn.Linear(hidden_dim + forecast_horizon, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Chamber 1 forward
        out_1, _ = self.chamber_1_gru(x)
        forecast = self.forecast_head(out_1[:, -1, :])
        
        # Detach forecast across the callosal firewall
        if self.firewall.detached:
            forecast_detached = forecast.detach()
        else:
            forecast_detached = forecast
            
        # Chamber 2 forward
        out_2, _ = self.chamber_2_gru(x)
        audit_in = torch.cat([out_2[:, -1, :], forecast_detached], dim=-1)
        anomaly_score = self.anomaly_head(audit_in)
        return forecast, anomaly_score
