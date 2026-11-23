# Project: Bicameral Networks Empirical Benchmarking Across 4 Canonical Deep Learning Pillars

## Architecture
Bicameral Networks implement functional depth lateralization, bifurcating neural architectures along the depth dimension into a Producer chamber (Chamber 1) and an Auditor chamber (Chamber 2) linked by a Digital Corpus Callosum gradient firewall.
- **Digital Corpus Callosum Firewall Operator**: $\mathcal{C}(h) = \text{stop\_gradient}(h)$. Enforces $\nabla_{\theta_1} \mathcal{L}_{\text{audit}} \equiv \mathbf{0}$ and $\nabla_{\theta_2} \mathcal{L}_{\text{prod}} \equiv \mathbf{0}$, ensuring mathematical orthogonality $\langle \nabla_{\Theta} \mathcal{L}_{\text{prod}}, \nabla_{\Theta} \mathcal{L}_{\text{audit}} \rangle \equiv 0$.
- **Pillar 1 (Dense MLP / Tabular Numbers)**: California Housing regression ($\mathcal{L}_{\text{prod}}$ = MSE) + residual outlier classification ($\mathcal{L}_{\text{audit}}$ = BCE). Evaluates capacity friction on low-dimensional single-goal tasks (Negative Control).
- **Pillar 2 (Spatial CNN / Vision)**: CIFAR-10 image reconstruction/classification + perceptual artifact/misclassification auditing. Eliminates convolutional filter distortion.
- **Pillar 3 (Sequential RNN / Chaotic ODE)**: Lorenz Attractor continuous chaotic ODE integration via RK4 + dynamic instability/bifurcation auditing. Eliminates BPTT recurrent transition drift.
- **Pillar 4 (Attentional Transformer / Language & QA)**: SmolLM-135M on SQuAD closed-book QA + internal factual self-verification auditing with detached activation forwarding (zero added parameters, 50% VRAM savings over dual-model external critic).
- **Execution Target**: `C:\Users\LENOVO\anaconda3\python.exe` with PyTorch 2.11.0+cu128 on NVIDIA GeForce RTX 4050 6GB Laptop GPU.

## Feature Inventory
| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| 1 | Callosal Firewall Operator | `CorpusCallosumFirewall` implementing strict `stop_gradient` with optional parametric leak $\lambda$ | M1 | Survey & R2 |
| 2 | Automated Firewall Verifier | Unit tests asserting $\nabla_{\theta_1} \mathcal{L}_{\text{audit}} \equiv \mathbf{0}$ across all models | M1 | Survey & Acceptance Criteria |
| 3 | Shared Metrics Suite | AUROC, ECE, Brier score, MSE, MAE, R2, accuracy, bootstrap 95% confidence intervals | M1 | Survey & R3 |
| 4 | Real Dataset Pipelines | Genuine loaders for California Housing, CIFAR-10, Lorenz RK4, and SQuAD (`rajpurkar/squad`) | M1 | Survey & R1 |
| 5 | Dense MLP Baseline & Bicameral | 6-layer MLP trunk vs 3/3 depth split; iso-depth and width-matched parameter parity | M2 | Survey & R1/R2 |
| 6 | MLP Benchmark Execution | Training and evaluation on California Housing with exact loss curves and metrics logging | M2 | Survey & R1/R3 |
| 7 | Spatial CNN Baseline & Bicameral | 8-block ConvNet vs 4/4 depth split with insulated channel-concatenated callosal payload | M3 | Survey & R1/R2 |
| 8 | CNN Benchmark Execution | Training and evaluation on CIFAR-10 with exact loss curves, PSNR, AUROC, ECE | M3 | Survey & R1/R3 |
| 9 | Sequential RNN Baseline & Bicameral | 4-layer GRU vs 2/2 depth split with detached rollout state forwarding | M4 | Survey & R1/R2 |
| 10 | RNN Benchmark Execution | Lorenz Attractor RK4 simulation, multi-step forecast rollout, dynamic instability audit | M4 | Survey & R1/R3 |
| 11 | Attentional Transformer Baseline & Bicameral | SmolLM-135M 30-layer backbone; Chamber 1 (0..14) + detached layer 15 + Chamber 2 (15..29) | M5 | Survey & R1/R2 |
| 12 | Transformer Benchmark Execution | Closed-book QA on SQuAD with EM, F1, AUROC, ECE, VRAM profiling on RTX 4050 | M5 | Survey & R1/R3 |
| 13 | Master E2E Test Suite | End-to-end verification harness asserting all 4 pillars run without mock data or errors | M6 / E2E | Acceptance Criteria |
| 14 | Comprehensive Findings Report | Objective report documenting methodology, firewall mechanics, exact empirical results across all 4 pillars | M6 | R3 & Acceptance Criteria |
| 15 | Empirical Comparison Tables & Figures | Publication-ready comparison tables (canonical 4 pillars, parameter counts, ablations) | M6 | R3 & Acceptance Criteria |

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1 | Callosal Firewall, Shared Utilities & Dataset Pipelines | `src/callosum.py`, `src/common/datasets.py`, `src/common/metrics.py`, `src/common/firewall_check.py`, tests | none | DONE |
| M2 | Pillar 1: Dense MLP Benchmark (California Housing) | `src/mlp_bicameral.py`, `benchmarks/run_pillar1_mlp.py`, baseline vs bicameral evaluation | M1 | IN_PROGRESS |
| M3 | Pillar 2: Spatial CNN Benchmark (CIFAR-10) | `src/cnn_bicameral.py`, `benchmarks/run_pillar2_cnn.py`, baseline vs bicameral evaluation | M1 | PLANNED |
| M4 | Pillar 3: Sequential RNN Benchmark (Lorenz Attractor ODE) | `src/rnn_bicameral.py`, `benchmarks/run_pillar3_rnn.py`, baseline vs bicameral evaluation | M1 | PLANNED |
| M5 | Pillar 4: Attentional Transformer Benchmark (SmolLM-135M on SQuAD) | `src/transformer_bicameral.py`, `benchmarks/run_pillar4_transformer.py`, baseline vs bicameral evaluation | M1 | PLANNED |
| M6 | Master Benchmark Orchestration, Empirical Findings Report & Summary Tables | `benchmarks/run_all.py`, `results/`, `FINDINGS_REPORT.md`, summary tables, loss curves | M2, M3, M4, M5 | PLANNED |
| E2E | E2E Testing Suite & Acceptance Verification | `tests/test_e2e_benchmarks.py`, `tests/test_integrity.py`, `TEST_READY.md` | M1 | PLANNED |

## Interface Contracts
### `src.callosum.CorpusCallosumFirewall`
- Inputs: `payload: torch.Tensor`
- Attributes: `detached: bool = True`, `leak_factor: float = 0.0`
- Forward: returns detached tensor if `detached=True` or leaky detached tensor if `0 < leak_factor < 1`.
- Invariant: `grad(L_audit) wrt Chamber 1 parameters == 0.0` identically when `detached=True`.

### `src.common.datasets`
- `get_california_housing_loaders(batch_size=64, val_split=0.2, random_state=42)` -> `(train_loader, val_loader, scaler)`
- `get_cifar10_loaders(batch_size=128, data_dir='./data')` -> `(train_loader, test_loader)`
- `get_lorenz_loaders(n_steps=10000, dt=0.01, seq_len=25, horizon=5, batch_size=64)` -> `(train_loader, val_loader)`
- `get_squad_qa_data(split_ratio=0.1, max_train_samples=2000, max_val_samples=500)` -> `(train_samples, val_samples)`

### `src.common.metrics`
- `compute_regression_metrics(y_true, y_pred)` -> `{'mse': float, 'mae': float, 'r2': float}`
- `compute_audit_metrics(y_true, probas)` -> `{'auroc': float, 'ece': float, 'brier': float}`
- `compute_classification_metrics(y_true, y_pred_logits)` -> `{'accuracy': float, 'top1': float}`

### `src.common.firewall_check`
- `verify_gradient_firewall(model, sample_input, audit_target)` -> `{'firewall_passed': bool, 'ch1_max_grad': float, 'ch1_grad_norm': float}`

## Code Layout
```
C:\Users\LENOVO\Desktop\bicameral-networks\
├── src\
│   ├── __init__.py
│   ├── callosum.py
│   ├── mlp_bicameral.py
│   ├── cnn_bicameral.py
│   ├── rnn_bicameral.py
│   ├── transformer_bicameral.py
│   └── common\
│       ├── __init__.py
│       ├── datasets.py
│       ├── metrics.py
│       └── firewall_check.py
├── benchmarks\
│   ├── run_pillar1_mlp.py
│   ├── run_pillar2_cnn.py
│   ├── run_pillar3_rnn.py
│   ├── run_pillar4_transformer.py
│   ├── run_ablation_firewall.py
│   ├── run_ablation_split.py
│   └── run_all.py
├── tests\
│   ├── test_callosum_firewall.py
│   ├── test_models.py
│   ├── test_datasets.py
│   ├── test_e2e_benchmarks.py
│   └── test_integrity.py
├── results\
│   ├── canonical_4pillars_summary.csv
│   ├── benchmark_metrics.json
│   ├── ablation_firewall.csv
│   ├── ablation_split_ratios.csv
│   └── logs\
├── FINDINGS_REPORT.md
└── PROJECT.md
```
