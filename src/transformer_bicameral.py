"""
================================================================================
Pillar 4: Attentional Transformer (Language & Reasoning Domain)
================================================================================
The Flagship Bicameral-LM Architecture:
- Single 30-layer Transformer backbone partitioned along depth:
  * Chamber 1 (Layers 0 to 14): Causal Autoregressive Synthesis
  * Digital Corpus Callosum: Hard Backward Graph Detachment (grad(L_audit) wrt Chamber 1 == 0)
  * Chamber 2 (Layers 15 to 29): Factual Consistency / Hallucination Auditor
================================================================================
"""

import copy
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, Any
from transformers import PreTrainedModel
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from .callosum import CorpusCallosumFirewall


class BicameralTransformer(nn.Module):
    """
    A single unified 30-layer Transformer whose physical depth is bifurcated into:
      1. Chamber 1 (Generative Hemisphere): Layers 0..14 + Causal LM Head
      2. Digital Corpus Callosum: Hard Gradient Detachment Barrier
      3. Chamber 2 (Auditing Hemisphere): Layers 15..29 + Audit Head
    """
    def __init__(
        self,
        base_model: PreTrainedModel,
        split_layer_idx: int = 15,
        detached: bool = True,
    ):
        super().__init__()
        self.config = base_model.config
        self.hidden_size = self.config.hidden_size
        self.split_layer_idx = split_layer_idx
        self.total_layers = self.config.num_hidden_layers

        # Shared Token Embeddings & Rotary Position Embeddings
        self.embed_tokens = base_model.model.embed_tokens
        self.rotary_emb = base_model.model.rotary_emb

        # Chamber 1: Layers 0 .. split_layer_idx - 1 (15 layers)
        self.chamber_1_layers = nn.ModuleList(
            [base_model.model.layers[i] for i in range(split_layer_idx)]
        )
        self.chamber_1_norm = LlamaRMSNorm(self.hidden_size, eps=self.config.rms_norm_eps)
        if hasattr(base_model.model, 'norm') and hasattr(base_model.model.norm, 'weight'):
            self.chamber_1_norm.weight.data.copy_(base_model.model.norm.weight.data)

        # Generative LM Head (576 -> 49152)
        self.lm_head = base_model.lm_head

        # Corpus Callosum Firewall (Gradient Detachment Barrier)
        self.firewall = CorpusCallosumFirewall(detached=detached)

        # Frozen trunk (Layers 0..split_layer_idx - 1) for Chamber 2 to guarantee strict invariance
        self.frozen_trunk = copy.deepcopy(self.chamber_1_layers)
        for p in self.frozen_trunk.parameters():
            p.requires_grad = False

        # Chamber 2: Layers split_layer_idx .. total_layers - 1 (15 layers)
        self.chamber_2_layers = nn.ModuleList(
            [base_model.model.layers[i] for i in range(split_layer_idx, self.total_layers)]
        )
        self.chamber_2_norm = LlamaRMSNorm(self.hidden_size, eps=self.config.rms_norm_eps)
        if hasattr(base_model.model, 'norm') and hasattr(base_model.model.norm, 'weight'):
            self.chamber_2_norm.weight.data.copy_(base_model.model.norm.weight.data)

        # Chamber 2 Audit Head: Multi-Layer Projection to scalar consistency score [0, 1]
        self.audit_head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward_chamber_1(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs forward pass through Chamber 1 (Generative Hemisphere)."""
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds

        if position_ids is None:
            position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device).unsqueeze(0)

        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for layer in self.chamber_1_layers:
            layer_outputs = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs

        normed_states = self.chamber_1_norm(hidden_states)
        logits = self.lm_head(normed_states)
        return logits, normed_states

    def forward_chamber_2(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Runs forward pass through Chamber 2 (Auditing Hemisphere) across the firewall."""
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        with torch.no_grad():
            hidden_states = self.embed_tokens(input_ids)
            position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device).unsqueeze(0)
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

            # Pass through frozen lower trunk
            for layer in self.frozen_trunk:
                layer_outputs = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
                hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs

            # Detach explicitly across the Callosal Firewall
            hidden_states = self.firewall(hidden_states)

        # Pass through Chamber 2 active auditing layers
        for layer in self.chamber_2_layers:
            layer_outputs = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs

        normed_states = self.chamber_2_norm(hidden_states)
        
        # Mean pooling over non-padding tokens
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand_as(normed_states).float()
            sum_embeddings = torch.sum(normed_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_embeddings / sum_mask
        else:
            pooled = torch.mean(normed_states, dim=1)

        scores = self.audit_head(pooled)
        return scores
