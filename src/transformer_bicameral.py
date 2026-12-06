"""
===============================================================================
Pillar 4: Attentional Transformer (Language & Reasoning Domain)
================================================================================
The Flagship Bicameral-LM Architecture & Baselines:
- Single 30-layer Transformer backbone partitioned along depth:
  * Chamber 1 (Layers 0 to 14): Causal Autoregressive Synthesis
  * Digital Corpus Callosum: Hard Backward Graph Detachment (grad(L_audit) wrt Chamber 1 == 0)
  * Chamber 2 (Layers 15 to 29): Factual Consistency / Hallucination Auditor

Baselines Evaluated:
  1. Monolithic Prompted Self-Eval / Echo Critic (30 shared layers, uninsulated audit head)
  2. Linear Probing (SAPLMA probe on frozen layer-15 representations)
  3. Dual-Model External Critic (2 separate full 135M models, 2x parameters & VRAM)
  4. Bicameral-LM (Ours): Single unified model, 0% added parameters, 50% VRAM savings.
================================================================================
"""

import math
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, Any, Union, List
from transformers import PreTrainedModel
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from transformers.masking_utils import create_causal_mask
from .callosum import CorpusCallosumFirewall


def _build_causal_mask(
    config: Any,
    inputs_embeds: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    position_ids: torch.LongTensor,
) -> Optional[torch.Tensor]:
    """Builds the 4D causal + padding mask expected by LlamaDecoderLayer."""
    return create_causal_mask(
        config=config,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        past_key_values=None,
        position_ids=position_ids,
    )


def _mean_pool(normed_states: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Mean pools hidden states across non-padding tokens."""
    if attention_mask is not None:
        mask_expanded = attention_mask.unsqueeze(-1).expand_as(normed_states).to(dtype=normed_states.dtype)
        sum_embeddings = torch.sum(normed_states * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask
    return torch.mean(normed_states, dim=1)


class TransformerModelOutput(tuple):
    """
    Dual-head model output tuple supporting both standard 2-tuple unpacking
    `(logits, audit_score) = model(input_ids)` and dict-like key access / attributes.
    """
    def __new__(cls, logits: torch.Tensor, audit_score: torch.Tensor):
        return super().__new__(cls, (logits, audit_score))

    def __init__(self, logits: torch.Tensor, audit_score: torch.Tensor):
        self.logits = logits
        self.y_pred = logits
        self.audit_score = audit_score
        self.audit_logits = audit_score
        self.audit = audit_score

    def __getitem__(self, key: Union[int, str]):
        if isinstance(key, str):
            if key in ("logits", "y_pred", "lm_logits", "preds"):
                return self.logits
            elif key in ("audit_score", "audit", "audit_logits", "scores"):
                return self.audit_score
            raise KeyError(f"Key '{key}' not found in TransformerModelOutput")
        return super().__getitem__(key)

    def keys(self):
        return ["logits", "audit_score"]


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
        leak_factor: float = 0.0,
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
        self.firewall = CorpusCallosumFirewall(detached=detached, leak_factor=leak_factor)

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

    def _run_chamber_1_backbone(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.LongTensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Runs shared embeddings and Chamber 1 layers (0 .. split_layer_idx - 1)."""
        _, seq_length = input_ids.shape
        device = input_ids.device

        inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds

        if position_ids is None:
            position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device).unsqueeze(0)

        causal_mask = _build_causal_mask(self.config, inputs_embeds, attention_mask, position_ids)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for layer in self.chamber_1_layers:
            layer_outputs = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs

        return hidden_states, causal_mask, position_ids, position_embeddings

    def forward_chamber_1(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs forward pass through Chamber 1 (Generative Hemisphere)."""
        mid_hidden, _, _, _ = self._run_chamber_1_backbone(
            input_ids, attention_mask=attention_mask, position_ids=position_ids
        )
        normed_states = self.chamber_1_norm(mid_hidden)
        logits = self.lm_head(normed_states)
        return logits, normed_states

    def forward_chamber_2(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        mid_hidden: Optional[torch.Tensor] = None,
        causal_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Runs forward pass through Chamber 2 (Auditing Hemisphere) across the firewall."""
        if mid_hidden is None:
            if self.firewall.detached and self.firewall.leak_factor == 0.0:
                with torch.no_grad():
                    mid_hidden, causal_mask, position_ids, position_embeddings = self._run_chamber_1_backbone(
                        input_ids, attention_mask=attention_mask, position_ids=position_ids
                    )
            else:
                mid_hidden, causal_mask, position_ids, position_embeddings = self._run_chamber_1_backbone(
                    input_ids, attention_mask=attention_mask, position_ids=position_ids
                )

        # Detach or scale backward gradients explicitly across the Callosal Firewall
        hidden_states = self.firewall(mid_hidden)

        # Pass through Chamber 2 active auditing layers
        for layer in self.chamber_2_layers:
            layer_outputs = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs

        normed_states = self.chamber_2_norm(hidden_states)
        pooled = _mean_pool(normed_states, attention_mask)
        return self.audit_head(pooled)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ) -> Union[TransformerModelOutput, Dict[str, torch.Tensor]]:
        """Unified single-backbone dual-head forward pass."""
        mid_hidden, causal_mask, position_ids, position_embeddings = self._run_chamber_1_backbone(
            input_ids, attention_mask=attention_mask
        )
        normed_ch1 = self.chamber_1_norm(mid_hidden)
        logits = self.lm_head(normed_ch1)

        audit_score = self.forward_chamber_2(
            input_ids,
            attention_mask=attention_mask,
            mid_hidden=mid_hidden,
            causal_mask=causal_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )
        out = TransformerModelOutput(logits, audit_score)
        if return_dict:
            return {"logits": logits, "audit_score": audit_score}
        return out

    @property
    def chamber_1_parameters(self):
        """Iterator over parameters belonging to Chamber 1 (Producer)."""
        yield from self.embed_tokens.parameters()
        yield from self.chamber_1_layers.parameters()
        yield from self.chamber_1_norm.parameters()
        yield from self.lm_head.parameters()

    @property
    def chamber_2_parameters(self):
        """Iterator over parameters belonging to Chamber 2 (Auditor)."""
        yield from self.chamber_2_layers.parameters()
        yield from self.chamber_2_norm.parameters()
        yield from self.audit_head.parameters()

    def count_parameters(self) -> Dict[str, int]:
        """Calculates total and chamber-specific parameter counts."""
        ch1_p = sum(p.numel() for p in self.chamber_1_parameters)
        ch2_p = sum(p.numel() for p in self.chamber_2_parameters)
        audit_head_p = sum(p.numel() for p in self.audit_head.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {
            "total": total,
            "chamber_1": ch1_p,
            "chamber_2": ch2_p,
            "audit_head": audit_head_p,
            "frozen_trunk": 0,
        }


class MonolithicTransformer(nn.Module):
    """
    Baseline 1: Monolithic Prompted Self-Evaluation / Echo Critic.
    A full 30-layer backbone with an uninsulated audit head: backpropagating
    the audit loss leaks gradients through all 30 layers, inducing echo chamber bias.
    """
    def __init__(self, base_model: PreTrainedModel):
        super().__init__()
        self.config = base_model.config
        self.hidden_size = self.config.hidden_size
        self.total_layers = self.config.num_hidden_layers

        self.embed_tokens = base_model.model.embed_tokens
        self.rotary_emb = base_model.model.rotary_emb
        self.layers = base_model.model.layers
        self.norm = base_model.model.norm
        self.lm_head = base_model.lm_head

        # Uninsulated audit head attached to pooled top-layer representations
        self.audit_head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ) -> Union[TransformerModelOutput, Dict[str, torch.Tensor]]:
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds
        position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device).unsqueeze(0)
        causal_mask = _build_causal_mask(self.config, inputs_embeds, attention_mask, position_ids)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for layer in self.layers:
            layer_outputs = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs

        normed_states = self.norm(hidden_states)
        logits = self.lm_head(normed_states)
        pooled = _mean_pool(normed_states, attention_mask)

        # Uninsulated audit prediction (gradients flow through all 30 layers)
        audit_score = self.audit_head(pooled)

        out = TransformerModelOutput(logits, audit_score)
        if return_dict:
            return {"logits": logits, "audit_score": audit_score}
        return out

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        audit = sum(p.numel() for p in self.audit_head.parameters())
        trunk = total - audit
        return {"total": total, "trunk": trunk, "audit_head": audit}


class LinearProbeTransformer(nn.Module):
    """
    Baseline 2: Linear Probing (SAPLMA).
    Base model is completely frozen up to Layer 15; a linear probe is trained
    on Layer 15 representations.
    """
    def __init__(self, base_model: PreTrainedModel, probe_layer_idx: int = 15):
        super().__init__()
        self.config = base_model.config
        self.hidden_size = self.config.hidden_size
        self.probe_layer_idx = probe_layer_idx

        self.embed_tokens = base_model.model.embed_tokens
        self.rotary_emb = base_model.model.rotary_emb
        self.layers = base_model.model.layers
        self.norm = base_model.model.norm
        self.lm_head = base_model.lm_head

        # Freeze all base model parameters
        for p in self.parameters():
            p.requires_grad = False

        # Trainable linear probe on layer-15 representations
        self.probe = nn.Sequential(
            nn.Linear(self.hidden_size, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ) -> Union[TransformerModelOutput, Dict[str, torch.Tensor]]:
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        with torch.no_grad():
            inputs_embeds = self.embed_tokens(input_ids)
            hidden_states = inputs_embeds
            position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device).unsqueeze(0)
            causal_mask = _build_causal_mask(self.config, inputs_embeds, attention_mask, position_ids)
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

            probe_hidden = None
            for idx, layer in enumerate(self.layers):
                layer_outputs = layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
                hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs
                if idx == self.probe_layer_idx - 1:
                    probe_hidden = hidden_states

            normed_states = self.norm(hidden_states)
            logits = self.lm_head(normed_states)

        # Probe on detached layer-15 representations
        if probe_hidden is None:
            probe_hidden = hidden_states

        pooled = _mean_pool(probe_hidden, attention_mask)
        pooled_normed = nn.functional.layer_norm(pooled.float(), (self.hidden_size,)).to(dtype=self.probe[0].weight.dtype)

        audit_score = self.probe(pooled_normed)
        out = TransformerModelOutput(logits, audit_score)
        if return_dict:
            return {"logits": logits, "audit_score": audit_score}
        return out

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.probe.parameters())
        return {"total": total, "trainable_probe": trainable}


class DualModelExternalCritic(nn.Module):
    """
    Baseline 3: Dual-Model External Critic.
    Loads two completely distinct full 135M models (Model 1: Producer, Model 2: Auditor),
    incurring 2x parameter overhead (270M) and 2x GPU VRAM.
    """
    def __init__(self, producer_model: PreTrainedModel, auditor_model: PreTrainedModel):
        super().__init__()
        self.producer = producer_model
        # In external critic setups, the generator is fixed while the critic is trained
        for p in self.producer.parameters():
            p.requires_grad = False
        self.auditor = auditor_model
        self.hidden_size = auditor_model.config.hidden_size

        self.audit_head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ) -> Union[TransformerModelOutput, Dict[str, torch.Tensor]]:
        # Producer pass
        prod_out = self.producer(input_ids, attention_mask=attention_mask, output_hidden_states=False)
        logits = prod_out.logits

        # Auditor pass
        audit_out = self.auditor(input_ids, attention_mask=attention_mask, output_hidden_states=True)
        last_hidden = audit_out.hidden_states[-1]
        pooled = _mean_pool(last_hidden, attention_mask)

        audit_score = self.audit_head(pooled)
        out = TransformerModelOutput(logits, audit_score)
        if return_dict:
            return {"logits": logits, "audit_score": audit_score}
        return out

    def count_parameters(self) -> Dict[str, int]:
        p1 = sum(p.numel() for p in self.producer.parameters())
        p2 = sum(p.numel() for p in self.auditor.parameters())
        ahead = sum(p.numel() for p in self.audit_head.parameters())
        return {"total": p1 + p2 + ahead, "producer": p1, "auditor": p2 + ahead}
