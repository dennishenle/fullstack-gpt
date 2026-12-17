#!/usr/bin/env bash
# resume.sh — continue the long run from the newest checkpoint (M4 safety
# net for sleep/hibernate/reboot). Restores weights, optimizer, LR schedule
# AND RNG state, so the next step is exactly the uninterrupted run's next step.
set -euo pipefail
cd "$(dirname "$0")/.."
# Say something IMMEDIATELY. Python's own banner is block-buffered behind the
# pipe of the recommended `... | tee run/train.log` invocation, so without this
# a resuming session shows a blank terminal until the first step line.
echo "[resume] $(date '+%H:%M:%S') continuing from $(readlink run/latest 2>/dev/null || echo 'the newest checkpoint')"
# Belt and braces: stream everything Python prints, not just explicit flush=True lines.
export PYTHONUNBUFFERED=1
if [ -d /run/systemd/system ] && command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --list >/dev/null 2>&1; then
    exec systemd-inhibit --what=sleep:idle:shutdown uv run train.py --resume auto "$@"
else
    exec uv run train.py --resume auto "$@"
fi
