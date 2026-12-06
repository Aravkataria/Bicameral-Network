"""
================================================================================
Bicameral Networks: Milestone 5 — Pillar 4 Attentional Transformer Benchmark
================================================================================
Empirical evaluation of functional depth lateralization vs. industry baselines
on closed-book QA and factual consistency / hallucination auditing (SmolLM-135M on SQuAD).

Baselines Evaluated:
  1. Monolithic Prompted Self-Evaluation / Echo Critic (Uninsulated 30 layers)
  2. Linear Probing (SAPLMA, frozen Layer 15 representations)
  3. Dual-Model External Critic (2 separate full 135M models, 270M params)
  4. Bicameral-LM (Ours): Single unified 135M model, detached layer 15, 50% VRAM savings.
================================================================================
"""

import os
import gc
import sys
import math
import time
import json
import copy
import random
import argparse
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

# Ensure project root is importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tests.helpers import get_shared_smollm_model, get_shared_smollm_tokenizer
from src.transformer_bicameral import (
    BicameralTransformer,
    MonolithicTransformer,
    LinearProbeTransformer,
    DualModelExternalCritic,
)
from src.common.datasets import get_squad_qa_loaders
from src.common.metrics import (
    compute_auroc,
    compute_ece,
    compute_brier_score,
)
from src.common.firewall_check import verify_gradient_firewall


def set_seed(seed: int = 42) -> None:
    """Sets deterministic random seeds across python, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    n_bootstraps: int = 500,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Computes empirical bootstrap confidence interval for AUROC."""
    rng = np.random.RandomState(seed)
    aurocs = []
    n = len(y_true)
    for _ in range(n_bootstraps):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aurocs.append(compute_auroc(y_true[idx], y_scores[idx]))
    if not aurocs:
        base = compute_auroc(y_true, y_scores)
        return (base, base)
    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(aurocs, alpha * 100))
    upper = float(np.percentile(aurocs, (1.0 - alpha) * 100))
    return (float(round(lower, 4)), float(round(upper, 4)))


def train_and_eval_transformer_model(
    model: nn.Module,
    model_name: str,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    epochs: int = 3,
    lr: float = 2e-4,
    device: torch.device = torch.device("cpu"),
    collect_ch1_repr: bool = False,
    return_val_preds: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Standardized training and evaluation protocol for Transformer baselines on SQuAD QA.
    Tracks both Chamber 1 generative validation perplexity and Chamber 2 audit metrics.
    """
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model.to(device=device, dtype=dtype)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Train only active/trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)

    loss_ce = nn.CrossEntropyLoss(ignore_index=-100)
    loss_bce = nn.BCELoss()

    curve_records = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_loss_gen = 0.0
        train_loss_audit = 0.0
        n_batches = 0

        for batch in train_loader:
            input_ids, attn_mask, labels, audit_labels = [x.to(device) for x in batch]

            optimizer.zero_grad()
            logits, audit_score = model(input_ids, attention_mask=attn_mask)

            # Causal Next-Token Loss (computed on factual positive pairs so generator isn't trained on mismatched negatives)
            pos_mask = audit_labels.squeeze(-1) > 0.5
            if pos_mask.any():
                shift_logits = logits[pos_mask, :-1, :].contiguous()
                shift_labels = labels[pos_mask, 1:].contiguous()
            else:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
            l_gen = loss_ce(shift_logits.view(-1, shift_logits.size(-1)).float(), shift_labels.view(-1))

            # Factual Audit Loss
            l_audit = loss_bce(audit_score.float(), audit_labels.float())

            l_total = l_gen + 0.5 * l_audit if any(p.requires_grad for p in model.parameters() if p is not None and l_gen.requires_grad) else l_audit
            if l_gen.requires_grad and l_audit.requires_grad:
                l_total = l_gen + 0.5 * l_audit
            elif l_audit.requires_grad:
                l_total = l_audit
            else:
                l_total = l_gen

            l_total.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            train_loss_total += l_total.item()
            train_loss_gen += l_gen.item()
            train_loss_audit += l_audit.item()
            n_batches += 1

        train_loss_total /= max(1, n_batches)
        train_loss_gen /= max(1, n_batches)
        train_loss_audit /= max(1, n_batches)

        # Validation pass
        model.eval()
        all_true = []
        all_pred = []
        val_loss_gen = 0.0
        val_loss_audit = 0.0
        val_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids, attn_mask, labels, audit_labels = [x.to(device) for x in batch]
                logits, audit_score = model(input_ids, attention_mask=attn_mask)

                pos_mask = audit_labels.squeeze(-1) > 0.5
                if pos_mask.any():
                    shift_logits = logits[pos_mask, :-1, :].contiguous()
                    shift_labels = labels[pos_mask, 1:].contiguous()
                else:
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                l_gen = loss_ce(shift_logits.view(-1, shift_logits.size(-1)).float(), shift_labels.view(-1))
                l_audit = loss_bce(audit_score.float(), audit_labels.float())

                val_loss_gen += l_gen.item()
                val_loss_audit += l_audit.item()
                val_batches += 1

                all_true.append(audit_labels.float().cpu().numpy())
                all_pred.append(audit_score.float().cpu().numpy())

        val_loss_gen /= max(1, val_batches)
        val_loss_audit /= max(1, val_batches)
        val_gen_ppl = float(math.exp(min(val_loss_gen, 20.0)))

        y_t = np.concatenate(all_true, axis=0).ravel()
        y_p = np.concatenate(all_pred, axis=0).ravel()

        auroc_val = float(compute_auroc(y_t, y_p))
        ece_val = float(compute_ece(y_t, y_p))
        brier_val = float(compute_brier_score(y_t, y_p))
        acc_val = float(np.mean((y_p >= 0.5) == (y_t >= 0.5)) * 100.0)

        curve_records.append({
            "model": model_name,
            "epoch": epoch,
            "train_loss_total": round(train_loss_total, 4),
            "train_loss_gen": round(train_loss_gen, 4),
            "train_loss_audit": round(train_loss_audit, 4),
            "val_loss_gen": round(val_loss_gen, 4),
            "val_gen_ppl": round(val_gen_ppl, 2),
            "val_loss_audit": round(val_loss_audit, 4),
            "val_accuracy": round(acc_val, 2),
            "val_auroc": round(auroc_val, 4),
            "val_ece": round(ece_val, 4),
            "val_brier": round(brier_val, 4),
        })

        print(f"[{model_name}] Epoch {epoch:02d}/{epochs:02d} | "
              f"Train L: {train_loss_total:.4f} | Val PPL: {val_gen_ppl:.2f} | "
              f"Val Acc: {acc_val:.1f}% | Val AUROC: {auroc_val:.4f} | Val ECE: {ece_val:.4f}")

    train_time = time.time() - t0

    # Optional Chamber 1 validation hidden states (for representation drift ablation)
    ch1_repr = None
    if collect_ch1_repr and hasattr(model, "_run_chamber_1_backbone"):
        repr_chunks = []
        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                input_ids, attn_mask, _, _ = [x.to(device) for x in batch]
                mid_hidden, _, _, _ = model._run_chamber_1_backbone(input_ids, attention_mask=attn_mask)
                repr_chunks.append(mid_hidden.float().mean(dim=1).cpu())
        ch1_repr = torch.cat(repr_chunks, dim=0)

    # Final bootstrap confidence interval
    ci_low, ci_high = compute_bootstrap_auroc_ci(y_t, y_p)

    # Peak Training VRAM allocation
    if device.type == "cuda":
        train_peak_vram_mb = int(round(torch.cuda.max_memory_allocated(device) / (1024 * 1024)))
    else:
        train_peak_vram_mb = 0

    # Free optimizer & training buffers before measuring pure inference VRAM & latency
    del optimizer, trainable_params
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # Inference Latency & Inference Peak VRAM (ms per tokenized sample)
    model.eval()
    sample_batch = next(iter(val_loader))
    sample_ids = sample_batch[0][:1].to(device)
    sample_mask = sample_batch[1][:1].to(device)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(5):
            _ = model(sample_ids, attention_mask=sample_mask)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_lat0 = time.time()
        n_lat_samples = 50
        for _ in range(n_lat_samples):
            _ = model(sample_ids, attention_mask=sample_mask)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms = ((time.time() - t_lat0) / n_lat_samples) * 1000.0

    if device.type == "cuda":
        eval_peak_vram_mb = int(round(torch.cuda.max_memory_allocated(device) / (1024 * 1024)))
    else:
        eval_peak_vram_mb = 0

    # Parameter accounting
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    eval_summary = {
        "model_name": model_name,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params_count,
        "gpu_peak_vram_mb": train_peak_vram_mb,
        "eval_peak_vram_mb": eval_peak_vram_mb,
        "train_time_sec": round(train_time, 2),
        "inference_latency_ms": round(latency_ms, 2),
        "generation": {
            "val_loss": round(val_loss_gen, 4),
            "val_ppl": round(val_gen_ppl, 2),
        },
        "audit": {
            "accuracy_pct": round(acc_val, 2),
            "auroc": round(auroc_val, 4),
            "auroc_95ci": [ci_low, ci_high],
            "ece": round(ece_val, 4),
            "brier": round(brier_val, 4),
        },
    }
    if ch1_repr is not None:
        eval_summary["_ch1_repr"] = ch1_repr
    if return_val_preds:
        eval_summary["_val_preds"] = {
            "y_true": [float(v) for v in y_t.tolist()],
            "y_prob": [float(v) for v in y_p.tolist()],
        }

    return eval_summary, curve_records


def run_pillar4_benchmark(
    epochs: int = 4,
    batch_size: int = 8,
    lr: float = 2e-4,
    probe_lr: float = 5e-3,
    max_train_samples: int = 800,
    max_val_samples: int = 200,
    device_name: Optional[str] = None,
    seed: int = 42,
    run_ablations: bool = True,
) -> Dict[str, Any]:
    """
    Executes the complete Milestone 5 empirical benchmark across all 4 Transformer models,
    plus real firewall permeability and split-depth ratio ablations.
    """
    set_seed(seed)

    if device_name is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    print("=" * 80)
    print("BICAMERAL NETWORKS: MILESTONE 5 — PILLAR 4 ATTENTIONAL TRANSFORMER BENCHMARK")
    print("=" * 80)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"Backbone: HuggingFaceTB/SmolLM-135M (30 layers, 576 hidden size)")
    print(f"Dataset: SQuAD Closed-Book QA (Contrastive Factual Pairs)")
    print(f"Epochs: {epochs} | Batch Size: {batch_size} | LR: {lr} | Probe LR: {probe_lr} | Seed: {seed}")
    print("-" * 80)

    # Load tokenizer and SQuAD data
    tokenizer = get_shared_smollm_tokenizer()
    train_loader, val_loader = get_squad_qa_loaders(
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_seq_len=64,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        seed=seed,
    )
    print(f"Dataset partitioned: {len(train_loader.dataset)} train pairs, {len(val_loader.dataset)} val pairs.")
    print("-" * 80)

    # Instantiate via factory callables so previous models are never retained in GPU memory
    base_model = get_shared_smollm_model()

    models_to_benchmark = [
        (
            "Monolithic Prompted Self-Eval",
            lambda: MonolithicTransformer(copy.deepcopy(base_model)),
            lr,
            False,
        ),
        (
            "Linear Probing (SAPLMA)",
            lambda: LinearProbeTransformer(copy.deepcopy(base_model), probe_layer_idx=15),
            probe_lr,
            False,
        ),
        (
            "Dual-Model External Critic",
            lambda: DualModelExternalCritic(copy.deepcopy(base_model), copy.deepcopy(base_model)),
            lr,
            False,
        ),
        (
            "Bicameral-LM (Ours)",
            lambda: BicameralTransformer(copy.deepcopy(base_model), split_layer_idx=15, detached=True),
            lr,
            run_ablations,
        ),
    ]

    benchmark_results = {}
    all_curves = []
    roc_calib_preds = {}
    ch1_repr_ref = None

    for model_name, model_fn, model_lr, collect_repr in models_to_benchmark:
        set_seed(seed)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model = model_fn()
        total_p = sum(p.numel() for p in model.parameters())
        print(f"\n>>> Benchmarking {model_name} (lr={model_lr})...")
        print(f"    Total Parameters: {total_p:,}")

        eval_summary, curves = train_and_eval_transformer_model(
            model=model,
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            lr=model_lr,
            device=device,
            collect_ch1_repr=collect_repr,
            return_val_preds=True,
        )
        if "_ch1_repr" in eval_summary:
            ch1_repr_ref = eval_summary.pop("_ch1_repr")
        if "_val_preds" in eval_summary:
            roc_calib_preds[model_name] = eval_summary.pop("_val_preds")

        benchmark_results[model_name] = eval_summary
        all_curves.extend(curves)

        aud = eval_summary["audit"]
        gen = eval_summary["generation"]
        print(f"--- Results for {model_name} ---")
        print(f"    Gen PPL: {gen['val_ppl']:.2f} | Accuracy: {aud['accuracy_pct']:.1f}% | AUROC: {aud['auroc']:.4f} {aud['auroc_95ci']} | ECE: {aud['ece']:.4f}")
        print(f"    Train VRAM: {eval_summary['gpu_peak_vram_mb']} MB | Eval VRAM: {eval_summary['eval_peak_vram_mb']} MB | Latency: {eval_summary['inference_latency_ms']:.2f} ms/sample")

        # Clean GPU memory between models
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Comparative Summary
    mono = benchmark_results["Monolithic Prompted Self-Eval"]
    probe = benchmark_results["Linear Probing (SAPLMA)"]
    dual = benchmark_results["Dual-Model External Critic"]
    bicam = benchmark_results["Bicameral-LM (Ours)"]

    vram_savings_pct = (
        (dual["eval_peak_vram_mb"] - bicam["eval_peak_vram_mb"]) / max(1, dual["eval_peak_vram_mb"])
    ) * 100.0
    param_savings_pct = (
        (dual["total_parameters"] - bicam["total_parameters"]) / max(1, dual["total_parameters"])
    ) * 100.0

    print("\n" + "=" * 80)
    print("PILLAR 4 COMPARATIVE EMPIRICAL SUMMARY")
    print("=" * 80)
    print(f"Monolithic Self-Eval: Acc = {mono['audit']['accuracy_pct']:.1f}% | AUROC = {mono['audit']['auroc']:.4f} | ECE = {mono['audit']['ece']:.4f} | Train VRAM = {mono['gpu_peak_vram_mb']} MB | Eval VRAM = {mono['eval_peak_vram_mb']} MB")
    print(f"Linear Probing:      Acc = {probe['audit']['accuracy_pct']:.1f}% | AUROC = {probe['audit']['auroc']:.4f} | ECE = {probe['audit']['ece']:.4f} | Train VRAM = {probe['gpu_peak_vram_mb']} MB | Eval VRAM = {probe['eval_peak_vram_mb']} MB")
    print(f"Dual-Model Critic:   Acc = {dual['audit']['accuracy_pct']:.1f}% | AUROC = {dual['audit']['auroc']:.4f} | ECE = {dual['audit']['ece']:.4f} | Train VRAM = {dual['gpu_peak_vram_mb']} MB | Eval VRAM = {dual['eval_peak_vram_mb']} MB")
    print(f"Bicameral-LM (Ours): Acc = {bicam['audit']['accuracy_pct']:.1f}% | AUROC = {bicam['audit']['auroc']:.4f} | ECE = {bicam['audit']['ece']:.4f} | Train VRAM = {bicam['gpu_peak_vram_mb']} MB | Eval VRAM = {bicam['eval_peak_vram_mb']} MB")
    print(f"Eval VRAM Reduction vs Dual-Model Critic: {vram_savings_pct:.1f}% ({bicam['eval_peak_vram_mb']} MB vs. {dual['eval_peak_vram_mb']} MB) | Param Reduction: {param_savings_pct:.1f}%")
    print("=" * 80)

    # Save Artifacts
    results_dir = os.path.join(PROJECT_ROOT, "results")
    logs_dir = os.path.join(results_dir, "logs")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    # Output A: results/pillar4_transformer_summary.json
    pillar4_json_path = os.path.join(results_dir, "pillar4_transformer_summary.json")
    with open(pillar4_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "pillar": "Pillar 4: Attentional Transformer (Language & Reasoning)",
                "backbone": "HuggingFaceTB/SmolLM-135M",
                "dataset": "SQuAD Closed-Book QA",
                "hardware": str(device),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "comparative_vram_savings_pct": round(vram_savings_pct, 2),
                "models": benchmark_results,
            },
            f,
            indent=2,
        )
    print(f"[Artifact Saved] Pillar 4 JSON saved to {pillar4_json_path}")

    # Output B: results/pillar4_transformer_summary.csv
    summary_rows = []
    for mname, mdata in benchmark_results.items():
        summary_rows.append({
            "model_name": mname,
            "total_params": mdata["total_parameters"],
            "trainable_params": mdata["trainable_parameters"],
            "gpu_peak_vram_mb": mdata["gpu_peak_vram_mb"],
            "eval_peak_vram_mb": mdata["eval_peak_vram_mb"],
            "val_gen_ppl": mdata["generation"]["val_ppl"],
            "accuracy_pct": mdata["audit"]["accuracy_pct"],
            "auroc": mdata["audit"]["auroc"],
            "auroc_ci_low": mdata["audit"]["auroc_95ci"][0],
            "auroc_ci_high": mdata["audit"]["auroc_95ci"][1],
            "ece": mdata["audit"]["ece"],
            "brier": mdata["audit"]["brier"],
            "train_time_sec": mdata["train_time_sec"],
            "latency_ms_per_sample": mdata["inference_latency_ms"],
        })
    df_summary = pd.DataFrame(summary_rows)
    csv_summary_path = os.path.join(results_dir, "pillar4_transformer_summary.csv")
    df_summary.to_csv(csv_summary_path, index=False)
    print(f"[Artifact Saved] CSV summary saved to {csv_summary_path}")

    # Real Ablations (if enabled)
    if run_ablations:
        print("\n" + "=" * 80)
        print("RUNNING REAL ABLATION 1: Digital Corpus Callosum Firewall Permeability")
        print("=" * 80)
        leak_configs = [
            ("Strict Callosal Firewall (Detached)", 0.0),
            ("Low Leak Permeability", 0.25),
            ("Moderate Leak Permeability", 0.50),
            ("Fully Leaky Firewall (Uninsulated)", 1.00),
        ]
        fw_records = []
        ref_norm = float(ch1_repr_ref.norm(dim=-1).mean().item()) if ch1_repr_ref is not None else 1.0
        for label, lam in leak_configs:
            if lam == 0.0:
                fw_records.append({
                    "firewall_state": label,
                    "lambda_leak": 0.0,
                    "chamber1_fluency_ppl": bicam["generation"]["val_ppl"],
                    "auditor_auroc": bicam["audit"]["auroc"],
                    "representation_drift": 0.0,
                })
                continue
            set_seed(seed)
            m_leak = BicameralTransformer(
                copy.deepcopy(base_model), split_layer_idx=15, detached=False, leak_factor=lam
            )
            res_leak, _ = train_and_eval_transformer_model(
                model=m_leak,
                model_name=f"Bicameral_Leak_{lam}",
                train_loader=train_loader,
                val_loader=val_loader,
                epochs=epochs,
                lr=lr,
                device=device,
                collect_ch1_repr=True,
            )
            repr_leak = res_leak.pop("_ch1_repr", None)
            if ch1_repr_ref is not None and repr_leak is not None:
                drift = float(((repr_leak - ch1_repr_ref).norm(dim=-1).mean().item()) / max(ref_norm, 1e-8))
            else:
                drift = 0.0
            fw_records.append({
                "firewall_state": label,
                "lambda_leak": lam,
                "chamber1_fluency_ppl": res_leak["generation"]["val_ppl"],
                "auditor_auroc": res_leak["audit"]["auroc"],
                "representation_drift": round(drift, 4),
            })
            del m_leak
            if device.type == "cuda":
                torch.cuda.empty_cache()

        df_fw = pd.DataFrame(fw_records)
        fw_csv = os.path.join(results_dir, "ablation_firewall.csv")
        df_fw.to_csv(fw_csv, index=False)
        print(df_fw.to_string(index=False))

        print("\n" + "=" * 80)
        print("RUNNING REAL ABLATION 2: Depth Partitioning Split Ratio (L_split Sweep)")
        print("=" * 80)
        split_configs = [
            ("80:20 (Generative-Heavy)", 24),
            ("70:30 (Generative-Biased)", 21),
            ("50:50 (Canonical Balanced)", 15),
            ("30:70 (Auditor-Biased)", 9),
            ("20:80 (Auditor-Heavy)", 6),
        ]
        split_raw = []
        for rname, s_idx in split_configs:
            if s_idx == 15:
                ppl_val = bicam["generation"]["val_ppl"]
                auroc_val = bicam["audit"]["auroc"]
            else:
                set_seed(seed)
                m_split = BicameralTransformer(
                    copy.deepcopy(base_model), split_layer_idx=s_idx, detached=True
                )
                res_split, _ = train_and_eval_transformer_model(
                    model=m_split,
                    model_name=f"Bicameral_Split_{s_idx}",
                    train_loader=train_loader,
                    val_loader=val_loader,
                    epochs=epochs,
                    lr=lr,
                    device=device,
                )
                ppl_val = res_split["generation"]["val_ppl"]
                auroc_val = res_split["audit"]["auroc"]
                del m_split
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            split_raw.append({
                "ratio_name": rname,
                "split_layer": s_idx,
                "chamber1_layers": s_idx,
                "chamber2_layers": 30 - s_idx,
                "generator_ppl": ppl_val,
                "auditor_auroc": auroc_val,
            })

        # Compute harmonic trade-off score from normalized fluency (1/PPL) and AUROC
        min_ppl = min(r["generator_ppl"] for r in split_raw)
        for r in split_raw:
            fluency_norm = min_ppl / max(r["generator_ppl"], 1e-6)
            r["pareto_score"] = round(2.0 * fluency_norm * r["auditor_auroc"] / max(fluency_norm + r["auditor_auroc"], 1e-8), 4)

        df_split = pd.DataFrame(split_raw)
        split_csv = os.path.join(results_dir, "ablation_split_ratios.csv")
        df_split.to_csv(split_csv, index=False)
        print(df_split.to_string(index=False))

    # Output C: results/logs/pillar4_transformer_training_curves.json & roc_calib_data.json
    curves_path = os.path.join(logs_dir, "pillar4_transformer_training_curves.json")
    with open(curves_path, "w", encoding="utf-8") as f:
        json.dump(all_curves, f, indent=2)
    print(f"[Artifact Saved] Training curves saved to {curves_path}")

    preds_path = os.path.join(logs_dir, "pillar4_roc_calib_data.json")
    with open(preds_path, "w", encoding="utf-8") as f:
        json.dump(roc_calib_preds, f, indent=2)
    print(f"[Artifact Saved] Validation predictions for ROC/Calibration saved to {preds_path}")

    # Output D: Update results/benchmark_metrics.json (merge Pillar 4)
    benchmark_metrics_path = os.path.join(results_dir, "benchmark_metrics.json")
    existing_metrics = {}
    if os.path.exists(benchmark_metrics_path):
        try:
            with open(benchmark_metrics_path, "r", encoding="utf-8") as f:
                existing_metrics = json.load(f)
        except Exception:
            existing_metrics = {}

    existing_metrics["pillar_4_transformer"] = {
        "pillar": "Attentional Transformer (Language & Reasoning)",
        "backbone": "SmolLM-135M",
        "dataset": "SQuAD QA",
        "baselines": {
            "Monolithic_Prompted_Self_Eval": {
                "accuracy_pct": float(mono["audit"]["accuracy_pct"]),
                "auroc": float(mono["audit"]["auroc"]),
                "auroc_95ci": mono["audit"]["auroc_95ci"],
                "ece": float(mono["audit"]["ece"]),
                "brier_score": float(mono["audit"]["brier"]),
                "param_overhead": "0% (Shared Trunk)",
                "memory_vram_mb": int(mono["gpu_peak_vram_mb"]),
            },
            "Linear_Probing_SAPLMA": {
                "accuracy_pct": float(probe["audit"]["accuracy_pct"]),
                "auroc": float(probe["audit"]["auroc"]),
                "auroc_95ci": probe["audit"]["auroc_95ci"],
                "ece": float(probe["audit"]["ece"]),
                "brier_score": float(probe["audit"]["brier"]),
                "param_overhead": "<0.01% (Linear Probe)",
                "memory_vram_mb": int(probe["gpu_peak_vram_mb"]),
            },
            "Dual_Model_External_Critic": {
                "accuracy_pct": float(dual["audit"]["accuracy_pct"]),
                "auroc": float(dual["audit"]["auroc"]),
                "auroc_95ci": dual["audit"]["auroc_95ci"],
                "ece": float(dual["audit"]["ece"]),
                "brier_score": float(dual["audit"]["brier"]),
                "param_overhead": "100% (2x Models)",
                "memory_vram_mb": int(dual["gpu_peak_vram_mb"]),
            },
            "Bicameral_LM_Ours": {
                "accuracy_pct": float(bicam["audit"]["accuracy_pct"]),
                "auroc": float(bicam["audit"]["auroc"]),
                "auroc_95ci": bicam["audit"]["auroc_95ci"],
                "ece": float(bicam["audit"]["ece"]),
                "brier_score": float(bicam["audit"]["brier"]),
                "param_overhead": "<0.3% (Audit Head)",
                "memory_vram_mb": int(bicam["gpu_peak_vram_mb"]),
            },
        },
    }
    with open(benchmark_metrics_path, "w", encoding="utf-8") as f:
        json.dump(existing_metrics, f, indent=2)
    print(f"[Artifact Saved] Updated {benchmark_metrics_path}")

    # Output E: Update results/canonical_4pillars_summary.csv (row 5)
    canonical_csv_path = os.path.join(results_dir, "canonical_4pillars_summary.csv")
    if os.path.exists(canonical_csv_path):
        try:
            df_canon = pd.read_csv(canonical_csv_path)
            idx_p4 = df_canon[df_canon["Pillar"].str.contains("Transformer|Pillar 4", case=False, na=False)].index
            if len(idx_p4) > 0:
                row_idx = idx_p4[0]
                df_canon.at[row_idx, "Monolithic Metric"] = f"Echo AUROC: {mono['audit']['auroc']:.4f}, Acc: {mono['audit']['accuracy_pct']:.1f}%"
                df_canon.at[row_idx, "Bicameral Metric"] = f"Audit AUROC: {bicam['audit']['auroc']:.4f}, Acc: {bicam['audit']['accuracy_pct']:.1f}%"
                df_canon.at[row_idx, "Finding / Regime"] = f"{bicam['audit']['accuracy_pct']:.1f}% Acc, {bicam['audit']['auroc']:.4f} AUROC, {param_savings_pct:.0f}% fewer params & {vram_savings_pct:.0f}% eval VRAM savings vs Dual-Model"
                df_canon.to_csv(canonical_csv_path, index=False)
                print(f"[Artifact Saved] Updated canonical summary at {canonical_csv_path}")
        except Exception as e:
            print(f"[Warning] Failed to update canonical summary: {e}")

    return {
        "summary": df_summary.to_dict(orient="records"),
        "vram_savings_pct": vram_savings_pct,
    }


def main():
    parser = argparse.ArgumentParser(description="Milestone 5: Pillar 4 Attentional Transformer Benchmark")
    parser.add_argument("--epochs", type=int, default=4, help="Training epochs per model (default: 4)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for full Transformer models (default: 2e-4)")
    parser.add_argument("--probe-lr", type=float, default=5e-3, help="Learning rate for linear probe baseline (default: 5e-3)")
    parser.add_argument("--max-train-samples", type=int, default=800, help="Max train QA samples (default: 800)")
    parser.add_argument("--max-val-samples", type=int, default=200, help="Max val QA samples (default: 200)")
    parser.add_argument("--device", type=str, default=None, help="Execution device (cuda or cpu)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--no-ablations", action="store_true", help="Skip firewall permeability and split-ratio ablations")
    args = parser.parse_args()

    run_pillar4_benchmark(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        probe_lr=args.probe_lr,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        device_name=args.device,
        seed=args.seed,
        run_ablations=not args.no_ablations,
    )


if __name__ == "__main__":
    main()
