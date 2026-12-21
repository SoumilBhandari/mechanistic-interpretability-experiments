#!/usr/bin/env bash
# After queue 1: does an episode history get 4B off the floor in the Shi env?
set -euo pipefail
cd "$(dirname "$0")/.."
while ! grep -q "QUEUE DONE" /private/tmp/claude-501/s/417230943690/scratchpad/queue1.log 2>/dev/null; do sleep 20; done
ENV=shihist PYTHONUNBUFFERED=1 .venv/bin/python src/behavior.py 4b 4 > results/behavior_4b_shihist.log 2>&1
echo QUEUE2 DONE
