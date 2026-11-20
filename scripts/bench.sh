#!/usr/bin/env bash
# bench.sh — M3 gate (Plan.md §1): 30 steps, real tok/s + peak VRAM + a
# <=18h projection for the token target. RUN THIS BEFORE THE LONG RUN.
# If the verdict says TOO SLOW: drop n_layers to 10 and/or shrink
# tokens_target in configs/train.yaml — the config is the only lever.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run train.py --bench
