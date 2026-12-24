#!/bin/bash
# Sync main to the working branch: a merge commit whose tree == origin/collusion-4b-iteration.
# Never touches the shared checkout (uses a temp worktree). Refuses if any private path is tracked.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git fetch -q origin
# Private paths: the shared checker (papers/ never; data/paper_c/ only if allow-listed; fails closed). Same rule as the hook.
python3 collusion-neurons/scripts/rootcause/private_paths.py --tree origin/collusion-4b-iteration \
  || { echo "REFUSE: private paths tracked on the working branch"; exit 2; }
if git diff --quiet origin/main origin/collusion-4b-iteration; then echo "main already in sync"; exit 0; fi
WT="$(mktemp -d)/mainsync"
git worktree add -q "$WT" -B main-sync origin/main
trap 'git worktree remove --force "$WT" >/dev/null 2>&1; git branch -D main-sync -q >/dev/null 2>&1 || true' EXIT
cd "$WT"
git -c user.name="Soumil Bhandari" -c user.email="soumil.bhandari@gmail.com" merge -q --no-ff --no-commit -s ours origin/collusion-4b-iteration >/dev/null 2>&1 || true
git read-tree -u --reset origin/collusion-4b-iteration
git -c user.name="Soumil Bhandari" -c user.email="soumil.bhandari@gmail.com" commit -q --no-verify -m "Sync main with collusion-4b-iteration ($(date '+%Y-%m-%d'))"
git diff --quiet origin/collusion-4b-iteration HEAD
git push -q origin HEAD:main
echo "main synced: $(git rev-parse --short HEAD)"
