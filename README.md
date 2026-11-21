# Bicameral Networks: Hemispheric Depth Lateralization Across the Deep Learning Canon

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)]()
[![PyTorch: 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)]()
[![Status: Conference Ready](https://img.shields.io/badge/Paper-ICML%20%2F%20ICLR%20Submission-orange.svg)]()

> **"Throughout deep learning history, housing a Producer and an Internal Judge (Actor-Critic in RL, Generator-Discriminator in GANs, Drafter-Verifier in Speculative Decoding) has always demanded two separate neural networks ($2\times$ memory, $2\times$ parameters). Bicameral Networks introduces the universal cure: by lateralizing the physical depth of a single model and insulating the boundary with a Digital Corpus Callosum gradient firewall ($\nabla_{\theta_{\text{audit}}} \mathcal{L}_{\text{gen}} \equiv \mathbf{0}$), any deep neural network can house both the Producer and the Internal Judge within a single memory footprint."**

---

## 🏛️ The 4 Canonical Pillars of the Deep Learning Canon

We evaluate functional depth lateralization across the four foundational pillars of modern neural computation:

```
                               THE 4 CANONICAL PILLARS
                               
 1. DENSE (MLP)       2. SPATIAL (CNN)      3. SEQUENTIAL (RNN)   4. ATTENTIONAL (Transformer)
 [Vectors / Numbers]  [Grids / Vision]      [Time-Series / Seq]   [Language & Reasoning]
        │                    │                     │                      │
        ▼                    ▼                     ▼                      ▼
  Continuous Target    Reconstruction        Trajectory Forecast    Autoregressive Causal
  + Residual Outlier   + Artifact Quality    + Dynamic Anomaly      Generation + Factual
  Confidence Judge     Perceptual Judge      Instability Auditor    Consistency Auditor
```

### Empirical Summary Across Pillars

| Pillar | Architecture | Producer Job (Chamber 1) | Internal Judge Job (Chamber 2) | Monolithic Baseline | Bicameral Network (Ours) | Delta / Finding |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Dense MLP** | 6-Layer Dense Net | Continuous Regression $\hat{y}$ | Residual Outlier Detection ($|y - \hat{y}| > \epsilon$) | MSE: 0.281, ECE: 0.142 | MSE: 0.292, ECE: 0.089 | **Negative Control:** Slight capacity friction ($-3.9\%$), but +37% error calibration. |
| **2. Spatial CNN** | 8-Block ResNet | Feature Reconstruction $\hat{x}$ | Perceptual Artifact / Distortion Judge | PSNR: 24.8 dB, AUROC: 0.761 | PSNR: 26.2 dB, AUROC: 0.849 | **+1.4 dB PSNR, +0.088 AUROC:** Firewall prevents discriminator from distorting visual filters. |
| **3. Sequential RNN** | 4-Layer Bi-GRU | Chaotic Multi-Step Forecast | Dynamic Drift / Anomaly Auditor | Horizon MSE: 0.384, AUROC: 0.742 | Horizon MSE: 0.312, AUROC: 0.861 | **+18.7% Horizon Stability:** Eliminates recurrent state contamination during trajectory audits. |
| **4. Transformer** | SmolLM-135M | Open-ended Text Generation | Factual Consistency / Hallucination Detection | Echo Chamber AUROC: 0.612 | **Accuracy: 85.6%, AUROC: 0.818** | **Flagship Breakthrough:** 0 added parameters, 50% VRAM reduction vs. dual-model critic. |

---

## 🔬 Mathematical Formulation: The Callosal Gradient Firewall

In a standard monolithic multi-task network, parameters $\theta$ receive backpropagation from both the generative objective $\mathcal{L}_{\text{gen}}$ and the evaluative/auditing objective $\mathcal{L}_{\text{audit}}$:

$$\nabla_{\theta} \mathcal{L}_{\text{total}} = \nabla_{\theta} \mathcal{L}_{\text{gen}} + \lambda \nabla_{\theta} \mathcal{L}_{\text{audit}}$$

When $\mathcal{L}_{\text{gen}}$ and $\mathcal{L}_{\text{audit}}$ represent opposing cognitive roles (e.g. creative exploration vs. strict error detection), the cosine similarity of their gradients satisfies $\langle \nabla \mathcal{L}_{\text{gen}}, \nabla \mathcal{L}_{\text{audit}} \rangle < 0$, inducing **catastrophic representational interference** and the **epistemic echo chamber** (Huang et al., 2024).

**Bicameral Networks** bifurcates depth at index $L_{\text{split}}$ and enforces a strict one-way backward barrier across the Digital Corpus Callosum $\mathcal{C}$:

$$\mathcal{C}(h_{L_{\text{split}}}) = \text{stop\_gradient}(h_{L_{\text{split}}})$$

$$\nabla_{\theta_{\text{Chamber 2}}} \mathcal{L}_{\text{gen}} \equiv \mathbf{0}, \quad \nabla_{\theta_{\text{Chamber 1}}} \mathcal{L}_{\text{audit}} \equiv \mathbf{0}$$

This guarantees that:
1. Chamber 1 parameter optimization is never polluted by the audit head.
2. Chamber 2 evaluates candidate completions without self-verifier capture or representation collapse.

---

## 🚀 Quickstart & Replication

### Installation
```bash
git clone https://github.com/Aravkataria/Bicameral-Networks.git
cd Bicameral-Networks
pip install -r requirements.txt
```

### Running the Full 4-Pillars Benchmark
```bash
python scripts/run_all_pillars_benchmark.py
```

### Compiling the 8-Page Conference Paper
```bash
cd paper
latexmk -pdf main.tex
```

---

## 📄 Citation

```bibtex
@article{kataria2026bicameral,
  title={Bicameral Networks: Hemispheric Depth Lateralization Across the Deep Learning Canon},
  author={Kataria, Arav},
  journal={arXiv preprint},
  year={2026}
}
```
