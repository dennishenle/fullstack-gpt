#!/usr/bin/env bash
# acquire_data.sh — M1: download the FineWeb-Edu slice + carve the eval split.
# ~10 GB raw text target (≈2-3B tokens); resumable (finished parquet files
# are cached by huggingface_hub).
#
# HF_HUB_CACHE: ~/.cache/huggingface/hub is ROOT-OWNED on this box (Nov 2026,
# probably unsloth leftovers) and unwritable for the user. Until
#   sudo chown -R dennis:dennis ~/.cache/huggingface
# is run, we redirect the download cache into the repo (gitignored). Once
# chowned, you can delete this export to use the default location again.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_CACHE="$PWD/.hf_cache"
mkdir -p "$HF_HUB_CACHE"
uv run data/acquire.py "$@"
