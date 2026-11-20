#!/usr/bin/env bash
# uv_setup.sh — one-command environment restore (Plan.md §2.1).
# uv.lock IS the pin; this recreates .venv (Python 3.12) from it.
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
uv run python - <<'EOF'
import torch, tiktoken
print("torch        :", torch.__version__)
print("cuda         :", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
enc = tiktoken.get_encoding("cl100k_base")
probe = "M0 round-trip check: Umläute äöü ß, code x=1, emoji 🙂"
assert enc.decode(enc.encode(probe)) == probe
print("tiktoken     :", enc.name, f"n_vocab={enc.n_vocab}  round-trip EXACT")
EOF
echo "environment ready (M0)"
