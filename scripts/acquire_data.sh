#!/usr/bin/env bash
# acquire_data.sh — M1: download the FineWeb-Edu slice + carve the eval split.
# ~10 GB raw text target (≈2-3B tokens); resumable (finished parquet files
# are cached by huggingface_hub).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run data/acquire.py
