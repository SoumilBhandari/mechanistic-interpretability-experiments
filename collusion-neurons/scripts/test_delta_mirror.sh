#!/bin/bash
# Tests of delta_mirror.sh, and of the nightly step that runs it, on local folders (HOST is dropped by a wrapper around the real rsync).
set -uo pipefail
R=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d "${TMPDIR:-/tmp}/mirror.XXXXXX"); trap 'rm -rf "$T"' EXIT; FAIL=0
ok() { if eval "$1"; then echo "ok $1"; else echo "FAIL $1"; FAIL=1; fi; }
S=$T/w; D="$T/my drive"; mkdir -p "$D/delta-mirror"
put() { mkdir -p "$(dirname "$S/$1")"; echo "$2" > "$S/$1"; }
put repo_em/collusion-neurons/results/cloud/a.out one
put repo_em/collusion-neurons/results/cloud/gen/k.jsonl gen
put repo_em/collusion-neurons/src/code.py code
put repo_em/collusion-neurons/data/private/key.json key
put repo_em/collusion-neurons/results/other.csv other
put repo_em/collusion-neurons/results/cloud/paper_c_scores.csv p
put repo_c/collusion-neurons/results/cloud/x.out private
put f1_stage0/logs/requests_1.jsonl req
put f1_stage0/logs/replies_1.jsonl reply
put archive/old.bundle old
put venv_vllm/x.py venv
put streams/f1_s0.log log
printf '#!/bin/bash\na=(); for x in "$@"; do a+=("${x#fake:}"); done; exec rsync "${a[@]}"\n' > "$T/rs"
printf '#!/bin/bash\necho "/dev/disk9 on %s (apfs, local)"\n' "$D" > "$T/mnt"; printf '#!/bin/bash\ntrue\n' > "$T/nomnt"
chmod +x "$T/rs" "$T/mnt" "$T/nomnt"
go() { DRIVE=$D HOST=fake SRC=$S RSYNC=$T/rs MOUNTS=${M:-$T/mnt} BUDGET_KB=${B:-1000000} bash "$R/delta_mirror.sh" > "$T/out" 2>&1; }
C="$D/delta-mirror/current"
M=$T/nomnt go; ok "[ $? = 0 ]"; ok '[ ! -e "$C" ]'
go; ok "[ $? = 0 ]"
want="f1_stage0/logs/requests_1.jsonl repo_em/collusion-neurons/results/cloud/a.out repo_em/collusion-neurons/results/cloud/gen/k.jsonl streams/f1_s0.log"
ok '[ "$(cd "$C" && find . -type f | sed "s#^./##" | LC_ALL=C sort | tr "\n" " " | sed "s/ $//")" = "$want" ]'
ok '[ "$(wc -l < "$D/delta-mirror/MANIFEST.tsv" | tr -d " ")" = 5 ]'
ok 'grep -q "a.out	$(echo one | shasum -a 256 | cut -d" " -f1)	4	" "$D/delta-mirror/MANIFEST.tsv"'
# a changed file: the old copy is kept; a file gone from Delta stays
echo two-longer > "$S/repo_em/collusion-neurons/results/cloud/a.out"; rm "$S/streams/f1_s0.log"; go; ok "[ $? = 0 ]"
ok 'grep -qx two-longer "$C/repo_em/collusion-neurons/results/cloud/a.out"'
ok 'grep -qx one "$D/delta-mirror/changed/$(date +%F)/repo_em/collusion-neurons/results/cloud/a.out"'
ok '[ -e "$C/streams/f1_s0.log" ]'
B=1 go; ok "[ $? = 1 ]"; ok 'grep -q "over its budget" "$T/out"'
mv "$S" "$S.gone"; go; ok "[ $? = 1 ]"; ok 'grep -q "rsync failed" "$T/out"'
# the loop's nightly step (scripts/stream_tick_mac.sh), with the two scripts it calls replaced
N=$T/loop; mkdir -p "$N/scripts" "$N/d"; git init -q "$N"
echo 'import os, sys; w = "--drive" in sys.argv; print("budgets ok" if w else "free ok"); sys.exit(int(os.environ.get("DRIVE_RC", 0)) if w else 0)' > "$N/scripts/disk_hygiene.py"
echo 'echo run >> runs; echo "delta mirror: said"; exit ${MIRROR_RC:-0}' > "$N/scripts/delta_mirror.sh"
night() { ( cd "$N" && D=$N/d; stamp() { cat; }; notify() { echo "ALERT $1"; }
  eval "$(sed -n '/^nightly() {/,/^}/p' "$R/stream_tick_mac.sh")"; nightly ) > "$T/out" 2>&1; }
runs() { cat "$N/runs" 2>/dev/null | wc -l | tr -d ' '; }
BUDGET=0 NIGHTLY_HOUR=0 night; ok '[ "$(runs)" = 0 ]'                 # off in the loop's own tests
NIGHTLY_HOUR=24 night; ok '[ "$(runs)" = 0 ]'                          # too early
NIGHTLY_HOUR=0 night; ok '[ "$(runs)" = 1 ]'; ok 'grep -q "free ok" "$T/out" && grep -q "budgets ok" "$T/out" && ! grep -q ALERT "$T/out"'
NIGHTLY_HOUR=0 night; ok '[ "$(runs)" = 1 ]'                           # once a day
rm "$N/.git/nightly.stamp"; MIRROR_RC=1 NIGHTLY_HOUR=0 night; ok 'grep -q "^ALERT The nightly copy" "$T/out"'
ok '! grep -q "budgets ok" "$T/out"'                                   # the drive check once a week
rm "$N/.git/nightly.stamp"; echo 2020-01 > "$N/.git/weekly.stamp"; DRIVE_RC=1 NIGHTLY_HOUR=0 night; ok 'grep -q "^ALERT Archive drive" "$T/out"'
[ "$FAIL" = 0 ] && echo "all passed"; exit $FAIL
