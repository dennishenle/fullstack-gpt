#!/usr/bin/env bash
# sft_prepare.sh — M7: smol-smoltalk -> masked token arrays in data_sft/ (one-time;
# ~970 MB dataset download on the first run).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run data/sft_prepare.py "$@"
