# Bicameral Networks: Hemispheric Depth Lateralization Across the Deep Learning Canon

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)]()
[![PyTorch: 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)]()
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24899146.svg)](https://doi.org/10.5281/zenodo.24899146)
[![Preprint PDF](https://img.shields.io/badge/Paper-PDF-informational.svg)](paper/main.pdf)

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

| Pillar | Architecture | Producer Job (Chamber 1) | Internal Judge Job (Chamber 2) | Monolithic Baseline | Bicameral Network (Matched) | Delta / Finding |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Dense MLP** | 6-Layer Dense Net | Continuous Regression $\hat{y}$ | Residual Outlier Detection | MSE: 0.2591, ECE: 0.0498 | MSE: 0.2631, ECE: 0.0252 | **Capacity Friction ($+1.57\%$ MSE):** $-49.4\%$ calibration error (ECE). |
| **2. Spatial CNN** | 8-Block ConvNet | Denoising Reconstruction $\hat{x}$ | Perceptual Artifact Judge | PSNR: 27.59 dB, MSE: 0.001742 | PSNR: 28.29 dB, MSE: 0.001482 | **$+0.70$ dB PSNR, $-14.9\%$ MSE:** Firewall prevents discriminator filter distortion. |
| **3. Sequential RNN** | 4-Layer GRU | Chaotic Multi-Step Forecast | Dynamic Instability Auditor | MSE: 0.0775, AUROC: 1.0000 | MSE: 0.0854, AUROC: 0.9984 | **Depth Trade-off ($+10.2\%$ MSE):** Cooperative precursor; 2 vs.\ 4 GRU layers. |
| **4. Transformer** | SmolLM-135M (15/15) | Causal QA LM | Factual Contrastive Audit | Acc: 58.5%, AUROC: 0.6358 | **Acc: 77.5%, AUROC: 0.8651** | **Single-Backbone Auditing:** $50\%$ fewer params & $30.4\%$ less eval VRAM vs.\ Dual-Model Critic. |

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

## 📄 Preprint & Citation

The preprint is available in [`paper/main.pdf`](paper/main.pdf) and archived on Zenodo at [`https://doi.org/10.5281/zenodo.24899146`](https://doi.org/10.5281/zenodo.24899146).

```bibtex
@misc{kataria2026bicameral,
  title={Bicameral Networks: Hemispheric Depth Lateralization Across Four Neural Architectures},
  author={Kataria, Arav},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.24899146},
  url={https://doi.org/10.5281/zenodo.24899146}
}
```
