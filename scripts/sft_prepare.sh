#!/usr/bin/env bash
# sft_prepare.sh — M7: dolly-15k -> masked token arrays in data_sft/ (one-time).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run data/sft_prepare.py "$@"
