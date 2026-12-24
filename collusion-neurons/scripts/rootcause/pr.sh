#!/bin/bash
# Pull requests for larger work, each in its own worktree so the shared checkout never switches branches.
#   pr.sh start <topic>      new worktree ../wt/<topic> on branch <topic>, cut from origin/main
#   pr.sh open "<title>"     (inside the worktree) check, push the branch, open a PR; title = the squash commit subject
#   pr.sh done <topic>       after the PR merges: remove the worktree and local branch
# Runner, ledger and pinned files (docs/PINNED_SET.txt) stay main-direct: open refuses a PR that touches them.
set -euo pipefail
cmd=${1:-}; arg=${2:-}
top=$(git rev-parse --show-toplevel); common=$(git rev-parse --git-common-dir)
main_wt=$(git worktree list --porcelain | awk 'NR==1{print $2}')
die() { echo "pr.sh: $*" >&2; exit 1; }
case "$cmd" in
  start)
    [[ "$arg" =~ ^[a-z0-9][a-z0-9-]{1,40}$ ]] || die "topic must be lowercase words joined by '-'"
    git fetch -q origin main
    wt="$(dirname "$main_wt")/wt/$arg"
    git worktree add -q -b "$arg" "$wt" origin/main
    echo "$wt" ;;
  open)
    [ -n "$arg" ] || die 'usage: pr.sh open "<title>"'
    br=$(git branch --show-current); [ "$br" != main ] && [ -n "$br" ] || die "run this inside a PR worktree, not on main"
    printf '%s\n' "$arg" > "$common/PR_TITLE_MSG"
    python3 "$top/collusion-neurons/scripts/rootcause/commit_msg.py" "$common/PR_TITLE_MSG" || die "title fails the commit bar"
    git fetch -q origin main
    pinned=$(git diff --name-only origin/main...HEAD | sed 's#^collusion-neurons/##' \
      | grep -Fxf "$top/collusion-neurons/docs/PINNED_SET.txt" || true)
    mainonly=$(git diff --name-only origin/main...HEAD | grep -E 'LEDGER|ledger_|BUDGET_DAILY|stream_tick|cloud/delta/|queue/' || true)
    [ -z "$pinned$mainonly" ] || die "these files stay main-direct, not in a PR:"$'\n'"$pinned$mainonly"
    git push -q -u origin "$br"
    gh pr create --head "$br" --base main --title "$arg" --body "${3:-}" ;;
  done)
    [ -n "$arg" ] || die "usage: pr.sh done <topic>"
    wt="$(dirname "$main_wt")/wt/$arg"
    [ -d "$wt" ] && git worktree remove "$wt"
    git -C "$main_wt" branch -D "$arg" 2>/dev/null || true
    echo "removed $arg; the shared checkout picks up the merge at the next daily push" ;;
  *) sed -n 2,7p "$0"; exit 2 ;;
esac
