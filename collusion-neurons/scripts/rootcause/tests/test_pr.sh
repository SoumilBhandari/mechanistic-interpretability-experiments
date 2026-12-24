#!/bin/bash
# Scratch-repo test for pr.sh: start makes a worktree off origin/main; open refuses bad titles, main, and main-direct files.
set -u; PR="$(cd "$(dirname "$0")/.." && pwd)/pr.sh"; RC="$(cd "$(dirname "$0")/.." && pwd)"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; fail=0
ok() { echo "ok $1"; }; bad() { echo "FAIL $1"; fail=1; }
git init -q --bare "$T/remote.git"; git clone -q "$T/remote.git" "$T/repo" 2>/dev/null; cd "$T/repo"
mkdir -p collusion-neurons/docs collusion-neurons/scripts/rootcause collusion-neurons/results
cp "$RC"/{commit_msg.py,private_text.py} collusion-neurons/scripts/rootcause/
echo results/LEDGER_MAC.md > collusion-neurons/docs/PINNED_SET.txt; echo a > collusion-neurons/x.txt
git add -A; git -c user.name=t -c user.email=t@t commit -qm "Seed the repo"; git push -q origin HEAD:main 2>/dev/null
git branch -M main; git remote set-head origin main 2>/dev/null
wt=$(bash "$PR" start add-thing 2>&1 | tail -1); [ -d "$wt" ] && ok start || bad "start: $wt"
cd "$wt"
bash "$PR" open "Update ledgers" >/dev/null 2>&1 && bad "bookkeeping title" || ok "title check"
mkdir -p collusion-neurons/results; echo b > collusion-neurons/results/LEDGER_MAC.md; git add -A; git -c user.name=t -c user.email=t@t commit -qm "Add a thing"
bash "$PR" open "Add a thing" 2>&1 | grep -q "main-direct" && ok "pinned refused" || bad "pinned refused"
cd "$T/repo"; bash "$PR" open "Add a thing" 2>&1 | grep -q "not on main" && ok "main refused" || bad "main refused"
bash "$PR" done add-thing >/dev/null && [ ! -d "$wt" ] && ok done || bad done
exit $fail
