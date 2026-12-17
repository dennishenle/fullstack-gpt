#!/usr/bin/env bash
# train.sh — the long run (M4). Plan.md §1 headless-reality checklist:
#   * survives shell exit: run inside tmux (or nohup), NOT bare in a terminal
#   * survives suspend: wrapped in systemd-inhibit below (blocks sleep/idle
#     suspend while training; Ctrl-C releases it)
#   * survives reboot/sleep anyway: checkpoints every ~300 steps ->
#     scripts/resume.sh picks up exactly where it stopped
#
# Recommended invocation from the repo root:
#   tmux new -s gpt 'mkdir -p run && scripts/train.sh 2>&1 | tee -a run/train.log'
#   (then detach with Ctrl-b d; reattach with: tmux attach -t gpt)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p run
# stdout is a pipe under the recommended `| tee` invocation: unbuffered Python
# keeps the banner + step lines visible while the run is warming up.
export PYTHONUNBUFFERED=1
if [ -d /run/systemd/system ] && command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --list >/dev/null 2>&1; then
    exec systemd-inhibit --what=sleep:idle:shutdown uv run train.py "$@"
else
    exec uv run train.py "$@"
fi
