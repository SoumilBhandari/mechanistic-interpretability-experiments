#!/bin/bash
# Delta drain check (INEFFICIENCIES E8): scripts/delta_drain.py, scripts/backlog_check.py and their use in
# scripts/delta_drain_mac.sh. Everything runs in a temp copy with a fake ssh, sinfo and osascript: nothing leaves this
# machine and no real state file or queue is touched. Run: bash tests/test_drain_detect.sh
set -u
R=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/drain.XXXXXX") || exit 1
T=$(cd "$T" && pwd -P)
trap 'rm -rf "$T"' EXIT
export PYTHONDONTWRITEBYTECODE=1
unset DRAIN_PCT DRAIN_STATE DRAIN_INTERVAL
PASS=0; FAIL=0
eq() { if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); else FAIL=$((FAIL + 1)); echo "FAIL [$1] got <$2> want <$3>"; fi; }

# ---- parser on a real sinfo sample, threshold edges, episodes
python3 - "$R" <<'S'
import sys
R = sys.argv[1]; sys.path.insert(0, R + "/scripts")
import delta_drain as d
seen = d.parse(open(R + "/tests/fixtures/sinfo_delta.txt").read())
def count(p): return sum(c for s, c in seen[p].items() if d.draining(s)), sum(seen[p].values())
assert count("gpuA40x4-interactive") == (90, 100), count("gpuA40x4-interactive")   # drng@ 89 + drain 1
assert count("gpuA100x4-interactive") == (81, 100)                                 # drng@ 79 + drain* 1 + drain 1
assert count("gpuA100x4") == (81, 99)                                              # the default partition's '*' stripped
assert count("cpu") == (100, 136)                                                  # resv counts; boot, plnd, mix do not
for s in ("drng", "drng@", "drain", "drain*", "maint", "maint~", "down", "down*", "down~", "resv", "resv@"):
    assert d.draining(s), s
for s in ("idle", "mix", "mix@", "alloc@", "boot^", "plnd", "comp", "mix-"):
    assert not d.draining(s), s
run = lambda n, old={}, pct=50: d.update({"p": {"drng@": n, "idle": 100 - n}}, ["p"], old, pct)
assert run(49)[1] == [] and run(50)[1] == [("DRAIN", "p", 50, 100)] and run(89, pct=90)[1] == []
assert run(90, pct=90)[1] == [("DRAIN", "p", 90, 100)]
st = run(90)[0]
assert run(60, st)[1] == []                                                        # same episode
assert run(10, st)[1] == [("CLEAR", "p", 10, 100)]
kept, ch = d.update({}, ["p"], st, 50)                                             # no data: no clear
assert ch == [] and kept["p"]["flag"] and kept["p"]["stale"]
print("parser ok")
S
eq parser $? 0

# ---- backlog_check on fake specs
W=$T/repo
mkdir -p "$W/scripts" "$W/src" "$W/queue/held" "$W/queue/done" "$W/cloud/delta/streams_x" "$W/results"
cp "$R/scripts/delta_drain_mac.sh" "$R/scripts/delta_drain.py" "$R/scripts/backlog_check.py" "$R/scripts/runner.py" "$W/scripts/"
echo PARTITION=gpuA40x4-interactive > "$W/cloud/delta/streams_x/x.env"
echo code > "$W/src/a.py"
H=$(shasum -a 256 "$W/src/a.py" | cut -d' ' -f1); Z=$(printf '0%.0s' $(seq 64))
spec() {   # name cmd [deps json]
  python3 -c 'import json,sys; json.dump(dict(id=sys.argv[2], cmd=sys.argv[3], deps=json.loads(sys.argv[4])), open(sys.argv[1], "w"))' \
    "$W/queue/held/$1.json" "$1" "$2" "${3:-[]}"
}
pin() { printf '(echo "%s  %s" | shasum -a 256 -c || exit 1) && ' "$1" "$2"; }
spec good "$(pin $H src/a.py) true"
spec goodvar "R1='$H'; $(pin '$R1' src/a.py) true"
spec bad "$(pin $Z src/a.py) true"
spec gone "$(pin $H src/no.py) true"
spec hole "OWN='__CSV_SHA_8B__'; $(pin $H src/a.py) $(pin '$OWN' results/x.csv) true"
spec dep "$(pin $H src/a.py) true" '["first"]'
spec nopin "true"
spec odd "$(pin $H src/a.py) shasum -a 256 -c sums.txt"
backlog() { { echo '| rank | spec | status | note |'; echo '|---|---|---|---|'; i=0
  for e in "$@"; do i=$((i + 1)); echo "| $i | ${e%:*} | ${e#*:} | n |"; done; } > "$W/queue/BACKLOG.md"; }
first() { OUT=$(python3 "$W/scripts/backlog_check.py" 2>&1); RC=$?; }
backlog good:BLOCKED bad:READY gone:READY hole:READY dep:READY nopin:READY odd:READY missing:READY goodvar:READY
first; eq first_ready "$OUT/$RC" "goodvar/0"
ALL=$(python3 "$W/scripts/backlog_check.py" --all)
why() { grep -q "^$1	.*$2" <<< "$ALL"; eq "why_$1" $? 0; }
why good 'checks pass'; why bad 'pin mismatch: src/a.py'; why gone 'src/no.py (missing)'; why hole 'unfilled pins: __CSV_SHA_8B__'
why dep 'deps not done: first'; why nopin 'no sha pins'; why odd 'could not be parsed'; why missing 'not in queue/held'
: > "$W/queue/done/first.json"; backlog dep:READY; first; eq dep_done "$OUT/$RC" "dep/0"
echo changed >> "$W/src/a.py"; backlog good:READY; first; eq changed_file "$OUT/$RC" "none READY/1"
echo code > "$W/src/a.py"
rm "$W/queue/BACKLOG.md"; first; eq no_backlog "$RC" 2
backlog bad:READY good:READY
BEFORE=$(cd "$W/queue" && find . -type f | sort | xargs shasum -a 256)

# ---- the drain loop with a fake ssh
M=$T/mac; mkdir -p "$M"
cat > "$M/ssh" <<'S'
#!/bin/bash
for a; do cmd=$a; done
echo x >> $M/n; k=$(sed -n "$(wc -l < $M/n | tr -d ' ')p" $M/plan)
echo "$*" >> $M/cmds
info() { printf 'gpuA40x4-interactive|drng@|%s\ngpuA40x4-interactive|alloc|%s\n' "$1" $((100 - $1)); }
case $k in
  drain) info 90 ;;
  ok) info 10 ;;
  cut) info 10; exit 255 ;;                       # partial output, then the connection drops
  fail) echo 'slurm_load_partitions: timed out' >&2; exit 1 ;;
  none) ;;
  hang) exec /bin/sleep 30 ;;
esac
S
printf '#!/bin/bash\necho "$*" >> $M/alerts\n' > "$M/osascript"
chmod +x "$M/ssh" "$M/osascript"
loop() {   # plan...
  : > "$M/n"; : > "$M/alerts"; : > "$M/cmds"; rm -f "$M/log"; printf '%s\n' "$@" > "$M/plan"
  env M="$M" LOG="$M/log" CYCLES=$# DRAIN_INTERVAL=0 TIMEOUT_S="${TMO:-20}" PATH="$M:$PATH" /bin/bash "$W/scripts/delta_drain_mac.sh" >/dev/null 2>&1; }
n() { grep -c -- "$1" "$2"; }
STATE=$W/results/cloud/delta_drain.state
loop drain drain fail cut none drain
eq once "$(n 'Delta draining: gpuA40x4-interactive 90/100; Mac backlog: good' "$M/alerts")/$(n 'Delta drain' "$M/alerts")" "1/1"
eq cut_no_clear "$(n 'drain cleared' "$M/alerts")" 0                  # the cut cycle's partial output is not read
eq only_alert "$(n . "$M/alerts")" 1                                  # no ssh-down alert from this loop
eq state "$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); p=d["partitions"]["gpuA40x4-interactive"]; print(d["flag"], p["draining"], p["nodes"], bool(d["time"]))' "$STATE")" "True 90 100 True"
eq ok_output_not_logged "$(n 'drng@|90' "$M/log")" 0
eq failure_logged "$(n 'slurm_load_partitions: timed out' "$M/log")" 1
eq one_ssh_per_cycle "$(n . "$M/cmds")" 6
loop drain; eq no_repeat_after_restart "$(n . "$M/alerts")" 0
loop ok ok; eq clear_once "$(n 'Delta drain cleared: gpuA40x4-interactive 10/100' "$M/alerts")/$(n . "$M/alerts")" "1/1"
loop drain ok drain; eq new_episodes "$(n 'Delta draining' "$M/alerts")/$(n 'drain cleared' "$M/alerts")" "2/1"
rm "$STATE"; backlog bad:READY; loop drain; eq none_ready "$(n 'Mac backlog: none READY' "$M/alerts")" 1
rm "$STATE"; rm "$W/queue/BACKLOG.md"; loop drain; eq broken_backlog "$(n 'Mac backlog: unknown (backlog_check failed)' "$M/alerts")" 1
backlog bad:READY good:READY
eq queue_untouched "$(cd "$W/queue" && find . -type f | sort | xargs shasum -a 256)" "$BEFORE"
rm "$STATE"; TMO=1; loop hang; TMO=20
eq hung_ssh "$(n . "$M/alerts")/$(n 'ssh exit 143' "$M/log")/$([ -e "$STATE" ] && echo state)" "0/1/"

# ---- the real remote command, run by a local shell
mkdir -p "$T/real"
printf '#!/bin/bash\nfor a; do cmd=$a; done\necho "$*" >> %s/ssh_args\nexec /bin/bash -c "$cmd"\n' "$T" > "$T/real/ssh"
printf '#!/bin/bash\necho "$*" >> %s/sinfo_args\ncat %s/tests/fixtures/sinfo_delta.txt\nexit ${SINFO_RC:-0}\n' "$T" "$R" > "$T/real/sinfo"
cp "$M/osascript" "$T/real/"; chmod +x "$T"/real/*
real() { : > "$M/alerts"; rm -f "$STATE" "$M/log" "$T/sinfo_args" "$T/ssh_args"
  env M="$M" LOG="$M/log" CYCLES=1 DRAIN_INTERVAL=0 PATH="$T/real:$PATH" "$@" /bin/bash "$W/scripts/delta_drain_mac.sh" >/dev/null 2>&1; }
real; eq real_alert "$(n 'gpuA40x4-interactive 90/100; Mac backlog: good' "$M/alerts")" 1
eq real_sinfo_args "$(cat "$T/sinfo_args")" "-h -o %P|%t|%D -p gpuA40x4-interactive"
eq real_ssh_options "$(n '^-n -o BatchMode=yes -o ConnectTimeout=20 delta sinfo ' "$T/ssh_args")" 1
real SINFO_RC=7; eq real_failure_changes_nothing "$(n . "$M/alerts")/$(n 'ssh exit 7' "$M/log")/$([ -e "$STATE" ] && echo state)" "0/1/"

echo "passed $PASS failed $FAIL"
[ "$FAIL" -eq 0 ]
