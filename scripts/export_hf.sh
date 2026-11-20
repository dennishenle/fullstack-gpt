#!/usr/bin/env bash
# export_hf.sh — M6: checkpoint -> loadable HF repo dir (hf_export/) with a
# numeric mirror-verification + transformers round-trip load. Pushing to the
# Hub is a SEPARATE conscious step (see the printed hint at the end).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run hf/export.py "$@"
