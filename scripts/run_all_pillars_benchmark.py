"""
================================================================================
Bicameral Networks: Master Benchmark Orchestrator Across the 4 Canonical Pillars
================================================================================
Executes all 4 real empirical benchmarks and real Transformer ablations:
  Pillar 1: Dense MLP (California Housing)
  Pillar 2: Spatial CNN (CIFAR-10)
  Pillar 3: Sequential RNN / GRU (Lorenz Attractor RK4)
  Pillar 4: Attentional Transformer (SmolLM-135M on SQuAD) + Real Ablations
================================================================================
"""

import os
import sys
import argparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmarks.run_pillar1_mlp import run_pillar1_benchmark
from benchmarks.run_pillar2_cnn import run_pillar2_benchmark
from benchmarks.run_pillar3_rnn import run_pillar3_benchmark
from benchmarks.run_pillar4_transformer import run_pillar4_benchmark


def main():
    parser = argparse.ArgumentParser(description="Run all 4 Bicameral Networks canonical benchmarks")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--skip-cnn", action="store_true", help="Skip full 50k CIFAR-10 run if already cached")
    args = parser.parse_args()

    print("=" * 80)
    print("EXECUTING BICAMERAL NETWORKS 4-PILLAR CANONICAL BENCHMARK SUITE")
    print("=" * 80)

    run_pillar1_benchmark(seed=args.seed)
    if not args.skip_cnn:
        run_pillar2_benchmark(seed=args.seed)
    run_pillar3_benchmark(seed=args.seed)
    run_pillar4_benchmark(seed=args.seed, run_ablations=True)

    print("\nAll canonical benchmarks and ablations completed cleanly.")


if __name__ == "__main__":
    main()
