#!/bin/bash
# Candidate pre-commit hook (ROOTCAUSE X1/X2/X3). NOT installed; main installs it after the advisor's ruling.
# Lints the STAGED blob (git show :path), i.e. the bytes that get committed, never the working tree.
#   - commits touching only results/ queue/ data/ logs pass untouched (runner auto-commits);
#   - shell_lint (fail-open pipes) and the Python 3.11 compile BLOCK;
#   - BLOCKS any staged path under papers/ or data/paper_c/private/, whatever the names (scripts/rootcause/private_paths.py;
#     advisor: privacy by path). Untracking (git rm --cached) is allowed.
#   - BLOCKS private references added to public files: papers@<sha>, papers/<file>, private labels (private_text.py);
#   - facts.py on staged HIGHLIGHTS/RESULTS/EXPERIMENTS/INSTRUMENTS/registry (staged blobs; warn-only unless ROOTCAUSE_FACTS_BLOCK=1);
#   - claim_lint on added lines of the CLAIM files (ADVISOR, BETS, RESULTS, HIGHLIGHTS, ...; not specs/rules) is WARN-ONLY unless ROOTCAUSE_CLAIM_BLOCK=1 (first week: warn).
# Replay mode (no blocking, for false-positive counts): precommit.sh --commit <sha>  lints that commit's changed files
# at that commit against its parent.  Exit: 0 pass/warn, 1 block.
set -uo pipefail
TOP=$(git rev-parse --show-toplevel) || exit 1
HERE=$(cd "$(dirname "$0")" && pwd)
PY311=$(uv python find 3.11 2>/dev/null || true)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/rc_hook.XXXXXX") || exit 1
trap 'rm -rf "$TMP"' EXIT
if [ "${1:-}" = --commit ]; then
  C=$2; REF="$C"; BASE="$C^"
  files=$(git diff-tree --no-commit-id --name-only -r --diff-filter=ACMR "$C")
  show() { git show "$C:$1"; }
else
  REF=""; BASE=HEAD
  files=$(git diff --cached --name-only --diff-filter=ACMR)
  show() { git show ":$1"; }
fi
# Private paths: papers/ and data/paper_c/private/ are never staged (private_paths.py).
if [ "${1:-}" = --commit ]; then
  out=$(python3 "$HERE/private_paths.py" $files) || echo "$out"
else
  out=$(python3 "$HERE/private_paths.py" --staged)
  rc=$?
  if [ $rc != 0 ]; then
    echo "BLOCK private path staged (papers/ and data/paper_c/private/ are never tracked; unstage with git rm --cached):"
    [ -n "$out" ] && sed 's/^/  /' <<< "$out" || echo "  private_paths.py could not check (rc=$rc): failing closed"
    exit 1
  fi
fi
if [ "${1:-}" != --commit ]; then   # private TEXT in public files (added lines only; labels from a private list)
  out=$(python3 "$HERE/private_text.py" --staged 2>/dev/null); rc=$?
  [ -n "$out" ] && sed 's/^/  /' <<< "$out"
  if [ $rc != 0 ]; then echo "BLOCK private reference in a public file (rewrite it, e.g. 'a private review file')"; exit 1; fi
fi
files=$(grep -v -E '(^|/)(papers|data/paper_c)/' <<< "$files" || true)
[ -n "$files" ] || exit 0
if ! grep -q -v -E '(^|/)(results|queue|data|logs)/' <<< "$files"; then echo "rootcause hook: runner-style commit, skipped"; exit 0; fi
block=0
while IFS= read -r f; do
  [ -n "$f" ] || continue
  case $f in */results/*|*/queue/*|*/data/*|*/logs/*|results/*|queue/*|data/*|logs/*) continue ;; esac
  t="$TMP/$(basename "$f")"; show "$f" > "$t" 2>/dev/null || continue
  case $f in
    *.sh|*.slurm)
      out=$(python3 "$HERE/shell_lint.py" "$t" | sed "s#^[^:]*:#$f:#") || true
      [ -z "$out" ] || echo "$out" | sed 's/^/WARN /'           # F1 (no pipefail anywhere) warns
      grep -q -E ' F[235] ' <<< "$out" && block=1 ;;           # F2/F3 (a check that cannot fail), F5 (a wait that cannot end) block
    *.py)
      if [ -n "$PY311" ]; then
        out=$("$PY311" -c 'import sys; compile(open(sys.argv[1], encoding="utf-8").read(), sys.argv[2], "exec")' "$t" "$f" 2>&1) \
          || { echo "PY3.11 FAIL $f: $(tail -n 1 <<< "$out")"; block=1; }
      fi ;;
    *.md)
      case $f in *ADVISOR.md|*BETS.md|*NOVELTY_BETS.md|*RESULTS.md|*HIGHLIGHTS.md|*PORTFOLIO.md|*IDEAS.md|*DISCOVERIES.md|*LOG.md|*PREDICTIONS.md) ;; *) continue ;; esac
      rel=${f#collusion-neurons/}
      out=$(cd "$TOP" && git diff -U0 "$BASE" $REF -- "$f" | grep '^+[^+]' | cut -c2- \
            | python3 "$HERE/claim_lint.py" --only WA - 2>/dev/null | sed "s#^-:#$rel:+#") || true
      if [ -n "$out" ]; then
        echo "$out" | sed 's/^/WARN claim /'
        [ "${ROOTCAUSE_CLAIM_BLOCK:-0}" = 1 ] && block=1
      fi ;;
  esac
done <<< "$files"
# Facts (ROOTCAUSE X4): when a fact file is staged, check the STAGED HIGHLIGHTS/RESULTS/INSTRUMENTS against the STAGED
# registry + INSTRUMENTS. Warn-only until main switches HIGHLIGHTS to generated headers (ROOTCAUSE_FACTS_BLOCK=1 blocks).
if [ "${1:-}" != --commit ] && grep -q -E '(^|/)(HIGHLIGHTS\.md|RESULTS\.md|EXPERIMENTS\.md|INSTRUMENTS\.md|results/TEST_REGISTRY\.md)$' <<< "$files"; then
  P=collusion-neurons/
  git cat-file -e ":${P}results/TEST_REGISTRY.md" 2>/dev/null || P=
  for g in HIGHLIGHTS.md RESULTS.md EXPERIMENTS.md INSTRUMENTS.md results/TEST_REGISTRY.md; do
    git show ":${P}$g" > "$TMP/fact_$(basename "$g")" 2>/dev/null || true
  done
  if [ -s "$TMP/fact_TEST_REGISTRY.md" ] && [ -s "$TMP/fact_INSTRUMENTS.md" ]; then
    fl=(); for x in HIGHLIGHTS RESULTS EXPERIMENTS INSTRUMENTS TEST_REGISTRY; do [ -s "$TMP/fact_$x.md" ] && fl+=("$TMP/fact_$x.md"); done
    out=$(python3 "$HERE/facts.py" check "${fl[@]}" \
          --registry "$TMP/fact_TEST_REGISTRY.md" --instruments "$TMP/fact_INSTRUMENTS.md" 2>&1)
    frc=$?
    if [ $frc != 0 ]; then
      grep -v '^[0-9]* FAIL' <<< "$out" | sed "s#$TMP/fact_##; s/^/WARN facts /"
      [ "${ROOTCAUSE_FACTS_BLOCK:-0}" = 1 ] && block=1
    fi
  fi
fi
[ "${1:-}" = --commit ] && exit 0
exit $block
