#!/usr/bin/env bash
# e2e_smoke.sh — the implementation gate on SYNTHETIC data (no download, no
# real training): tokenizer round-trip, shard+loader contract, loss
# decrease, BYTE-FOR-BYTE resume, generate, HF wrapper. Under a minute.
# GGUF gate (needs llama-cpp-python, compiled on first use):
#   uv run --with llama-cpp-python test/gguf_smoke.py
set -euo pipefail
cd "$(dirname "$0")/.."
uv run test/smoke.py
