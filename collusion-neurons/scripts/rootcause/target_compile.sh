#!/bin/bash
# Compile every tracked .py under src/ scripts/ cloud/ with the TARGET interpreter (Delta: Python 3.11), on the Mac.
# ROOTCAUSE.md class C1 ("verified on a different environment than it runs in"): Mac tests run 3.12+, so syntax that is
# legal only in 3.12 (PEP 701 f-strings, `type` aliases, ...) passes every Mac test and dies on Delta.
# Uses uv to provide the interpreter (uv python install 3.11 once; ~30 MB). Writes nothing in the repo.
# Usage: scripts/rootcause/target_compile.sh [version]   Exit 0 = all compile; 1 = a file fails; 2 = no interpreter.
set -uo pipefail
V=${1:-3.11}
cd "$(dirname "$0")/../.." || exit 2
PY=$(uv python find "$V" 2>/dev/null) || { echo "no Python $V: run 'uv python install $V'"; exit 2; }
fail=0
while IFS= read -r -d '' f; do
  case $f in papers/*|data/paper_c/*) continue ;; esac
  if ! out=$("$PY" -c 'import sys; compile(open(sys.argv[1], encoding="utf-8").read(), sys.argv[1], "exec")' "$f" 2>&1); then
    echo "FAIL $f: $(tail -n 1 <<< "$out")"; fail=1
  fi
done < <(git ls-files -z -- 'src/*.py' 'scripts/*.py' 'cloud/*.py' 'tests/*.py')
[ $fail = 0 ] && echo "OK: all tracked .py compile under $($PY -V)"
exit $fail
