#!/usr/bin/env bash
# tokenize.sh — M2: raw text -> uint32 .bin shards + index.json + eval.bin,
# then the data acceptance report (round-trips, tokens/byte, totals).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run data/tokenize_shard.py
uv run data/sample.py
