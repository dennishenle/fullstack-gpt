#!/usr/bin/env bash
# e2e_smoke.sh — the implementation gate on SYNTHETIC data (no download, no
# real training): tokenizer round-trip, shard+loader contract, loss
# decrease, BYTE-FOR-BYTE resume, generate, HF wrapper. ~1-2 min on the 5090.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run test/smoke.py
