#!/usr/bin/env bash
# resume.sh — continue the long run from the newest checkpoint (M4 safety
# net for sleep/hibernate/reboot). Restores weights, optimizer, LR schedule
# AND RNG state, so the next step is exactly the uninterrupted run's next step.
set -euo pipefail
cd "$(dirname "$0")/.."
exec systemd-inhibit --what=sleep:idle:shutdown \
    uv run train.py --resume auto "$@"
