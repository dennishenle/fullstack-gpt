#!/usr/bin/env bash
# acquire_data.sh — M1: download the FineWeb-Edu slice + carve the eval split.
# ~10 GB raw text target (≈2-3B tokens); resumable (finished parquet files
# are cached by huggingface_hub).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -n "${HF_HUB_CACHE:-}" ]; then
    mkdir -p "$HF_HUB_CACHE"
fi
uv run data/acquire.py "$@"
