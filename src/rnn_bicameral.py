"""
================================================================================
Pillar 3: Sequential RNN / GRU (Temporal Domain)
================================================================================
Compares Monolithic vs. Bicameral architectures on chaotic time-series
forecasting and dynamic instability / anomaly auditing (Lorenz Attractor ODE).
- Monolithic: 4 shared GRU layers with joint trajectory loss and anomaly audit loss.
- Bicameral: 2 layers Chamber 1 (Trajectory Forecaster), 2 layers Chamber 2 (Anomaly Auditor),
  separated by the Digital Corpus Callosum firewall.
================================================================================
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Any, Optional, Union
from .callosum import CorpusCallosumFirewall


class RNNModelOutput(tuple):
    """
    Dual-head model output tuple supporting both standard 2-tuple unpacking
    `(forecast, anomaly_score) = model(x)` and dict-like key access / attributes.
    """
    def __new__(cls, forecast: torch.Tensor, anomaly_score: torch.Tensor):
        return super().__new__(cls, (forecast, anomaly_score))

    def __init__(self, forecast: torch.Tensor, anomaly_score: torch.Tensor):
        self.forecast = forecast
        self.y_pred = forecast
        self.pred = forecast
        self.anomaly_score = anomaly_score
        self.audit_score = anomaly_score
        self.audit_logits = anomaly_score
        self.audit = anomaly_score

    def __getitem__(self, key: Union[int, str]):
        if isinstance(key, str):
            if key in ("forecast", "y_pred", "pred", "trajectory"):
                return self.forecast
            elif key in ("anomaly_score", "audit_score", "audit", "audit_logits"):
                return self.anomaly_score
            raise KeyError(f"Key '{key}' not found in RNNModelOutput")
        return super().__getitem__(key)

    def keys(self):
        return ["forecast", "anomaly_score"]


class MonolithicRNN(nn.Module):
    """4-layer GRU with shared temporal trunk and dual output heads."""
    def __init__(
        self,
        in_features: int = 1,
        hidden_dim: int = 64,
        forecast_horizon: int = 5,
        num_layers: int = 4,
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.forecast_horizon = forecast_horizon
        self.num_layers = num_layers

        # Shared temporal trunk (4 GRU layers)
        self.gru = nn.GRU(in_features, hidden_dim, num_layers=num_layers, batch_first=True)
        self.forecast_head = nn.Linear(hidden_dim, forecast_horizon)

        # Uninsulated anomaly head: audit loss backpropagates directly into GRU trunk
        self.auditor_head = nn.Sequential(
            nn.Linear(hidden_dim + forecast_horizon, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(
        self, x: torch.Tensor, return_dict: bool = False
    ) -> Union[RNNModelOutput, Dict[str, torch.Tensor]]:
        out, h_n = self.gru(x)
        last_hidden = out[:, -1, :]  # [batch, hidden_dim]
        forecast = self.forecast_head(last_hidden)  # [batch, horizon]

        # Uninsulated backward gradient flow into recurrent trunk
        audit_in = torch.cat([last_hidden, forecast], dim=-1)
        anomaly_score = self.auditor_head(audit_in)

        output = RNNModelOutput(forecast, anomaly_score)
        if return_dict:
            return {"forecast": forecast, "anomaly_score": anomaly_score}
        return output

    def count_parameters(self) -> Dict[str, int]:
        """Calculates total and sub-module parameter counts."""
        gru_p = sum(p.numel() for p in self.gru.parameters())
        fc_p = sum(p.numel() for p in self.forecast_head.parameters())
        aud_p = sum(p.numel() for p in self.auditor_head.parameters())
        total = gru_p + fc_p + aud_p
        return {
            "total": total,
            "gru": gru_p,
            "forecast_head": fc_p,
            "auditor_head": aud_p,
            "trunk": gru_p,
        }


class BicameralRNN(nn.Module):
    """
    Bicameral 4-layer GRU:
      Chamber 1 (2 layers): Producer (Autoregressive Trajectory Forecaster)
      Corpus Callosum: Backward Graph Detachment Firewall
      Chamber 2 (2 layers): Dynamic Anomaly / Divergence Auditor
    """
    def __init__(
        self,
        in_features: int = 1,
        hidden_dim: int = 64,
        forecast_horizon: int = 5,
        num_layers: int = 2,
        detached: bool = True,
        leak_factor: float = 0.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.forecast_horizon = forecast_horizon
        self.num_layers = num_layers

        # Chamber 1: Forecaster GRU (2 layers)
        self.chamber_1_gru = nn.GRU(in_features, hidden_dim, num_layers=num_layers, batch_first=True)
        self.forecast_head = nn.Linear(hidden_dim, forecast_horizon)

        # Digital Corpus Callosum Firewall
        self.firewall = CorpusCallosumFirewall(detached=detached, leak_factor=leak_factor)

        # Chamber 2: Auditor GRU (2 layers)
        self.chamber_2_gru = nn.GRU(in_features, hidden_dim, num_layers=num_layers, batch_first=True)
        self.anomaly_head = nn.Sequential(
            nn.Linear(hidden_dim + forecast_horizon, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(
        self, x: torch.Tensor, return_dict: bool = False
    ) -> Union[RNNModelOutput, Dict[str, torch.Tensor]]:
        # Chamber 1 forward
        out_1, _ = self.chamber_1_gru(x)
        forecast = self.forecast_head(out_1[:, -1, :])

        # Detach forecast across the callosal firewall
        forecast_detached = self.firewall(payload=forecast)

        # Chamber 2 forward
        out_2, _ = self.chamber_2_gru(x)
        audit_in = torch.cat([out_2[:, -1, :], forecast_detached], dim=-1)
        anomaly_score = self.anomaly_head(audit_in)

        output = RNNModelOutput(forecast, anomaly_score)
        if return_dict:
            return {"forecast": forecast, "anomaly_score": anomaly_score}
        return output

    @property
    def chamber_1_parameters(self):
        """Iterator over parameters belonging to Chamber 1 (Producer)."""
        yield from self.chamber_1_gru.parameters()
        yield from self.forecast_head.parameters()

    @property
    def chamber_2_parameters(self):
        """Iterator over parameters belonging to Chamber 2 (Auditor)."""
        yield from self.chamber_2_gru.parameters()
        yield from self.anomaly_head.parameters()

    def count_parameters(self) -> Dict[str, int]:
        """Calculates total and chamber-specific parameter counts."""
        ch1_p = sum(p.numel() for p in self.chamber_1_parameters)
        ch2_p = sum(p.numel() for p in self.chamber_2_parameters)
        total = ch1_p + ch2_p
        return {
            "total": total,
            "chamber_1": ch1_p,
            "chamber_2": ch2_p,
        }
