#!/usr/bin/env bash
# train_sft.sh — M7: instruction tuning on top of the pretrained checkpoint.
# One epoch of smol-smoltalk (~28k steps, 20-40 min on the 5090). Same headless
# rules as the pretraining run: tmux + systemd-inhibit, resumable at any point.
#
#   tmux new -s sft 'scripts/train_sft.sh 2>&1 | tee -a run_sft/sft.log'
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f data_sft/train_ids.bin ] || { echo "run scripts/sft_prepare.sh first"; exit 1; }
mkdir -p run_sft   # so `| tee -a run_sft/sft.log` works on a fresh checkout
exec systemd-inhibit --what=sleep:idle:shutdown \
    uv run train_sft.py "$@"
