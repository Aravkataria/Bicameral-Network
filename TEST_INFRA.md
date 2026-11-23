# E2E Test Infra: Bicameral Networks Empirical Benchmarking

## Test Philosophy
- **Requirement-Driven & Opaque-Box**: Tests are derived strictly from `ORIGINAL_REQUEST.md` and user specifications, treating implementation components as black/opaque boxes where possible.
- **Strict Mathematical Orthogonality**: The Digital Corpus Callosum gradient firewall must guarantee $\nabla_{\theta_1} \mathcal{L}_{\text{audit}} \equiv \mathbf{0}$ identically across all architectures.
- **Genuine Execution Without Mocks**: No mock data, no synthetic toy fallbacks where real datasets exist, no hardcoded lookup tables or dummy metrics.
- **Systematic 4-Tier Methodology**:
  - **Tier 1 - Feature Coverage**: Comprehensive verification of all 4 canonical deep learning pillars (MLP, CNN, RNN, Transformer) covering baseline models, bicameral models, and real dataset loaders.
  - **Tier 2 - Boundary & Corner Cases**: Edge cases including firewall leak factors ($\lambda=0.0$ strict stop-gradient vs $\lambda > 0.0$ leaky), minimum/maximum batch sizes, sequence lengths, tensor shapes, and device allocation (CPU vs CUDA).
  - **Tier 3 - Cross-Feature Combinations**: Cross-architecture firewall invariants, multi-task metric consistency (regression MSE/MAE/R2, classification accuracy/top-1, audit AUROC/ECE/Brier), parameter parity, and depth lateralization split ratios.
  - **Tier 4 - Real-World Empirical Benchmark Execution & Integrity**: Automated verification of end-to-end benchmark runs (`run_pillar1_mlp.py`, `run_pillar2_cnn.py`, `run_pillar3_rnn.py`, `run_pillar4_transformer.py`), verifying loss trajectory generation, checkpoint saving, metric table integrity on disk, and absence of cheating artifacts.

## Feature Inventory & Test Mapping
| # | Feature Area | Requirement Reference | Tier 1 (Coverage) | Tier 2 (Boundary) | Tier 3 (Cross-Feature) | Tier 4 (Workload) |
|---|--------------|-----------------------|:-----------------:|:-----------------:|:----------------------:|:-----------------:|
| 1 | Callosal Gradient Firewall | R2, AC29 | 5 tests | 5 tests | 3 tests | 2 tests |
| 2 | Pillar 1: Dense MLP (Tabular) | R1, AC28, AC30 | 5 tests | 5 tests | 3 tests | 2 tests |
| 3 | Pillar 2: Spatial CNN (Vision) | R1, AC28, AC30 | 5 tests | 5 tests | 3 tests | 2 tests |
| 4 | Pillar 3: Sequential RNN (Time-Series) | R1, AC28, AC30 | 5 tests | 5 tests | 3 tests | 2 tests |
| 5 | Pillar 4: Attentional Transformer (Language) | R1, AC28, AC30 | 5 tests | 5 tests | 3 tests | 2 tests |
| 6 | Shared Datasets & Metric Suites | R1, R3, AC30, AC31 | 5 tests | 5 tests | 3 tests | 2 tests |
| 7 | Benchmark Outputs & Anti-Cheating | R3, AC31, AC34, AC35 | 5 tests | 5 tests | 3 tests | 3 tests |

## Test Architecture
- **Environment**: Python 3.10+ (`C:\Users\LENOVO\anaconda3\python.exe`) with PyTorch, Scikit-learn, Torchvision, Transformers, Datasets.
- **Test Discovery & Runner**:
  - Primary runner: `C:\Users\LENOVO\anaconda3\python.exe -m pytest tests/test_e2e_benchmarks.py tests/test_integrity.py -v`
  - Fallback runner: `C:\Users\LENOVO\anaconda3\python.exe -m unittest discover tests -p "test_*.py"`
- **Test File Distribution**:
  - `tests/test_callosum_firewall.py`: Unit and invariant tests for the Digital Corpus Callosum operator.
  - `tests/test_models.py`: Model architecture, parameter counts, chamber bifurcations, and forward passes.
  - `tests/test_datasets.py`: Real data loaders, caching, batching, and input shapes.
  - `tests/test_e2e_benchmarks.py`: Opaque-box E2E tests executing benchmark pipelines and asserting genuine training dynamics.
  - `tests/test_integrity.py`: Forensic audit tests checking for absence of hardcoded metrics, zero gradients on Chamber 1, and valid file artifacts in `results/`.

## Real-World Application Scenarios (Tier 4)
| # | Scenario | Features Exercised | Expected Behavior |
|---|----------|--------------------|-------------------|
| 1 | End-to-End California Housing MLP Benchmark | Pillar 1 MLP, Datasets, Metrics, Firewall | Completes training, decreases MSE loss, logs validation metrics, verifies $\nabla_{\theta_1} \mathcal{L}_{\text{audit}} \equiv 0$. |
| 2 | End-to-End CIFAR-10 CNN Benchmark | Pillar 2 CNN, Datasets, Metrics, Firewall | Trains baseline & bicameral CNNs, computes classification accuracy and audit AUROC/ECE, outputs logs. |
| 3 | End-to-End Lorenz Attractor RNN Benchmark | Pillar 3 RNN, Datasets, Metrics, Firewall | Simulates RK4 Lorenz chaotic trajectory, trains GRU, evaluates dynamic bifurcation/divergence audit. |
| 4 | End-to-End SQuAD SmolLM Transformer Benchmark | Pillar 4 Transformer, SQuAD Loader, Firewall | Executes QA training/eval forward pass with detached Chamber 2, computes exact EM/F1 and AUROC without OOM. |
| 5 | Master Benchmark Execution & Output Integrity | Full Pipeline, Artifact Generation | Verifies `results/canonical_4pillars_summary.csv` and `results/benchmark_metrics.json` exist, have non-trivial metrics, and match ground-truth log traces. |

## Pass/Fail Criteria
1. Exit code 0 for test suite execution.
2. Zero failed assertions across all tiers.
3. Every bicameral model satisfies $\max(|\nabla_{\theta_1} \mathcal{L}_{\text{audit}}|) == 0.0$ (or $< 10^{-8}$ float precision).
4. Zero synthetic mock data or mock lookup tables found in tests or benchmarks.
