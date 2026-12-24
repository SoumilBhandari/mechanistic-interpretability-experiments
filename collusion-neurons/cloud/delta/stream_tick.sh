#!/bin/bash
# Generic TICK for one STREAM of chunked Delta jobs (generalises TICK=1 of run_p1_chunks.sh, which stays as it is).
# One tick is non-blocking and idempotent: resolve the stream's last submitted job from sacct and its .out file, then
# submit the next chunk of the current unit (or the next unit after DONE) with sbatch --parsable, never --wait.
# Login node, after `source cloud/delta/env.sh` (needs W and REPO). Keep this file OUTSIDE $REPO ($W/stream_ctl/): an
# untracked file under cloud/ makes the P1 job's clean-tree assert fail.
#   bash stream_tick.sh <stream>     one tick of one stream. Exit 0 = waiting, submitted, held or FINISHED; 1 = REPORT.
#   bash stream_tick.sh --all        one tick of every $W/streams/*.env, each between "@@STREAM s" and "@@END s <rc>".
#                                    Exit 0. Run every 300 s from the Mac: scripts/stream_tick_mac.sh.
#
# $W/streams/<stream>.env   KEY=VALUE lines (parsed, not sourced; no quotes):
#   PARTITION ACCOUNT GPUS          required; PARTITION must be a *-interactive one (1 h chunks), or the batch partition
#                                   gpuA40x4 with TIME=<h>:00:00, 1 to 48 h: a chunk is then that long, and is reserved whole
#   QUEUE                           default $W/streams/<stream>.queue
#   MEM CPUS TIME                   optional sbatch overrides of the job script's own (MEM like 80g)
#   EXPECT_SHA                      optional: HEAD of $REPO must equal it at submit; also exported to the job
#   SINCE                           optional sacct -S for recovering a job id (default: the date on the PREP line)
#   ENABLED                         0 = held: the tick does nothing. Default 1
#   GUARD_FILE GUARD_SHA256         optional: submit only while that file still has that sha256 (p1_to_stream.sh)
#   REQUIRE_GLOBAL_CAP              1 = refuse to submit while $W/streams/global.env is missing. Default 0
#   STOP_FILE                       optional: while this file exists (a job writes it to stop its experiment) nothing is
#                                   submitted and the tick REPORTs, also after CLEARED. A leading $W/ or $REPO/ expands
#   REPO                            optional absolute path: this stream's checkout (e.g. a worktree), replacing the
#                                   caller's $REPO for EXPECT_SHA, script and file: paths, --chdir, and the job's $REPO
# $W/streams/global.env (optional; not a stream)   GLOBAL_CAP_GPUH=<charged GPU-h>, optional UNKNOWN_BILLING=<billing>.
#   If present, no chunk of any stream is submitted unless billed + outstanding + this chunk <= the cap: billed = sum of
#   billing x elapsed_s over the result lines of ALL $W/streams/*.log; outstanding = 1 h (or its PREP line's chunk_s) per job still unresolved in any
#   log; billing units are 1000 per charged GPU-h per hour. A log line without billing= takes its PREP line's estimate,
#   else UNKNOWN_BILLING, else the tick REPORTs.
#   PER-PREFIX caps, same file: GLOBAL_CAP_GPUH_<prefix>=<charged GPU-h> covers the streams named <prefix>_*, summed over
#   $W/streams/<prefix>_*.log only (e.g. GLOBAL_CAP_GPUH_em=40, GLOBAL_CAP_GPUH_f1=46). The prefix is the stream name up to
#   its first "_". The plain GLOBAL_CAP_GPUH stays optional and still covers ALL logs; a stream must pass every cap that
#   applies to it. A stream to which none applies is not capped, unless it says REQUIRE_GLOBAL_CAP=1 (then it REPORTs).
#   A capped submit also exports CN_CAP_LEFT_GPUH (the tightest cap minus billed and outstanding, this chunk included in
#   what is left), CN_RESERVED_GPUH (the outstanding part, same cap) and CN_GPUH_PER_H (this chunk's rate) to the job.
# $W/streams/<stream>.queue  one unit per line, run in order, 7 TAB-separated non-empty fields (# comments allowed):
#   unit_id  script  export_vars  chunk_cap  total_seconds_cap  done_check  planned_stop_regex
#   script: absolute, or relative to $REPO; a leading $W/ or $REPO/ is expanded. export_vars: K=V,K=V or "-".
#   done_check: ;-separated conditions, ALL required on top of COMPLETED 0:0: "file:<path, relative to $REPO>" (must
#   exist after, and must NOT exist before a submit) and "line:<exact line of the job's .out>".
#   planned_stop_regex: ERE; a job is PLANNED only if FAILED 75:0 AND its .out has a matching line.
# $W/streams/<stream>.log    append-only, the p1_chunks.log grammar with unit=<id>: PREP SUBMIT NOSUBMIT PLANNED DONE
#   REPORT CLEARED START FINISHED. It holds the chunk counts and seconds used: never delete or edit it.
# $W/state/<stream>.json     snapshot of the log, rewritten atomically each tick, for reading only.
#
# A REPORT is sticky and stops THIS stream only, until the cause is understood and you append
#   CLEARED unit=<id> <reason>        (unit=- for a config or queue REPORT; add elapsed_s=<s> for time not yet counted)
# Jobs are named cns.<stream>.<unit>. A stream never cancels anything and only resolves job ids from its own log (or,
# after a cut-off submit, jobs of its own name). Streams on one interactive partition share its single slot (MaxJobsPU=1): each
# waits while any job of this user is there, so none has a guaranteed turn.
set -uo pipefail

usage() { echo "usage: $0 <stream>|--all" >&2; exit 2; }
[ $# -eq 1 ] || usage
: "${W:?source cloud/delta/env.sh}" "${REPO:?}"
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0") || exit 1
SDIR=$W/streams
NAME_RE='^[A-Za-z0-9_][A-Za-z0-9_-]*$'
UNIT_RE='^[A-Za-z0-9_][A-Za-z0-9_.-]*$'
CHUNK_S=3600                           # MaxTime of every interactive partition; a batch stream's TIME replaces it (read_env)

if [ "$1" = --all ]; then
  trap '' HUP PIPE
  # TERM, then KILL 10 s later (a KILLed tick leaves a lock with a dead pid on this host, which the next tick breaks)
  TMO=""; command -v timeout >/dev/null 2>&1 && TMO="timeout -k 10 ${STREAM_TIMEOUT_S:-120}"
  any=0
  for f in "$SDIR"/*.env; do
    [ -f "$f" ] || continue
    s=${f##*/}; s=${s%.env}
    [ "$s" != global ] || continue
    if ! [[ $s =~ $NAME_RE ]]; then echo "NOTE ignoring $f: bad stream name"; continue; fi
    any=1
    echo "@@STREAM $s"
    $TMO bash "$SELF" "$s" </dev/null; rc=$?
    echo "@@END $s $rc"
  done
  [ "$any" = 1 ] || echo "NOTE no streams in $SDIR"
  exit 0
fi

S=$1
[[ $S =~ $NAME_RE ]] && [ "$S" != global ] || usage
[ -f "$SDIR/$S.env" ] || { echo "REPORT unit=- stream=$S no $SDIR/$S.env"; exit 1; }

# The tick runs as a child with its output in a file (see run_p1_chunks.sh: writing straight to a dropped ssh session can
# leak buffered text into a later $(...), e.g. the job id read from sbatch).
if [ "${CN_STREAM_CHILD:-}" != "$S" ]; then
  trap '' HUP PIPE
  buf=$(mktemp) || { echo "REPORT unit=- stream=$S mktemp failed"; exit 1; }
  CN_STREAM_CHILD=$S bash "$SELF" "$S" > "$buf" 2>&1; rc=$?
  cat "$buf"; rm -f "$buf"
  exit "$rc"
fi
unset CN_STREAM_CHILD EXPECT_SHA
# the controller's own SLURM_* must not reach the job through --export=ALL
for v in $(compgen -e | grep -E '^(SLURM|SBATCH|SRUN)_'); do [ "$v" = SLURM_CONF ] || unset "$v"; done

LOG=$SDIR/$S.log
LOCKDIR=$SDIR/$S.lock
STATE_DIR=${STATE_DIR:-$W/state}
ME=$(id -un)
HOST=$(hostname)
PREFIX=cns.$S.
U=-
PARTITION="" ACCOUNT="" GPUS="" QUEUE=$SDIR/$S.queue MEM="" CPUS="" TIME="" E_SHA="" SINCE="" ENABLED=1 GUARD_FILE="" GUARD_SHA256=""
REQUIRE_GLOBAL_CAP=0
STOP_FILE=""
CAP_LEFT="" RATE_H="" RESERVED=""
unset CN_CAP_LEFT_GPUH CN_GPUH_PER_H CN_RESERVED_GPUH          # only this tick's own figures may reach a job
QUNITS=""
GLOBAL=$SDIR/global.env
GLOCK=$SDIR/global.lock
GHELD=0

now() { date '+%FT%T'; }
say() { local rc=0; echo "$*" >> "$LOG" || rc=1; echo "$*"; return $rc; }
report() { say "REPORT unit=$U time=$(now) $*"; exit 1; }
wait_tick() { echo "WAIT unit=$U $*"; exit 0; }

last_entry() { awk -v u="unit=$1" '$2 == u && $1 ~ /^(PREP|SUBMIT|NOSUBMIT|PLANNED|DONE|REPORT|CLEARED)$/ {k = $1} END {print k}' "$LOG" 2>/dev/null; }
last_line() { awk -v u="unit=$1" '$2 == u && $1 ~ /^(PREP|SUBMIT|NOSUBMIT|PLANNED|DONE|REPORT|CLEARED)$/ {k = $0} END {print k}' "$LOG" 2>/dev/null; }
log_units() { awk '$1 ~ /^(PREP|SUBMIT|NOSUBMIT|PLANNED|DONE|REPORT|CLEARED)$/ && $2 ~ /^unit=/ {u = substr($2, 6); if (!(u in s)) {s[u] = 1; print u}}' "$LOG" 2>/dev/null; }
n_subs() { awk -v u="unit=$1" '$1 == "SUBMIT" && $2 == u {n++} END {print n + 0}' "$LOG" 2>/dev/null; }
sum_key() {   # unit, key: sum of key=<number> over the unit's lines
  awk -v u="unit=$1" -v p="$2=" '$2 == u { for (i = 3; i <= NF; i++) if (index($i, p) == 1) s += substr($i, length(p) + 1) } END {print s + 0}' "$LOG" 2>/dev/null
}

write_state() {
  local f=$STATE_DIR/$S.json t u sep="" line
  mkdir -p "$STATE_DIR" 2>/dev/null || return 0
  t=$f.tmp.$$
  {
    printf '{"updated": "%s", "stream": "%s", "partition": "%s", "enabled": "%s", "units": {' "$(now)" "$S" "$PARTITION" "$ENABLED"
    for u in $( { printf '%s\n' $QUNITS; log_units; } | awk 'NF && !s[$0]++'); do
      [[ $u =~ $UNIT_RE || $u = - ]] || continue
      line=$(last_line "$u")
      printf '%s"%s": {"chunks": %s, "used_s": %s, "last_entry": "%s", "job": "%s", "last_exit": "%s"}' "$sep" "$u" \
        "$(n_subs "$u" || echo 0)" "$(sum_key "$u" elapsed_s || echo 0)" "${line%% *}" \
        "$(sed -n 's/.* job=\([0-9]*\).*/\1/p' <<< "$line")" "$(sed -n 's/.* exit=\([0-9:]*\).*/\1/p' <<< "$line")"
      sep=", "
    done
    printf '}}\n'
  } > "$t" && mv "$t" "$f"
}

on_exit() {
  global_unlock
  write_state
  rm -f "$LOCKDIR/owner"; rmdir "$LOCKDIR"
}
global_unlock() { [ "$GHELD" = 1 ] || return 0; rm -f "$GLOCK/owner"; rmdir "$GLOCK"; GHELD=0; }
# One submission at a time across streams: held from the cap check until this chunk's PREP line (which reserves it).
global_lock() {
  local o opid ohost
  if ! mkdir "$GLOCK" 2>/dev/null; then
    o=$(cat "$GLOCK/owner" 2>/dev/null)
    read -r opid ohost <<< "$o"
    if [[ $opid =~ ^[0-9]+$ ]] && [ "$ohost" = "$HOST" ] && ! kill -0 "$opid" 2>/dev/null; then
      rm -f "$GLOCK/owner"; rmdir "$GLOCK" 2>/dev/null
    elif [ -n "$(find "$GLOCK" -maxdepth 0 -mmin +30 2>/dev/null)" ]; then
      echo "REPORT unit=- stream=$S $GLOCK is over 30 min old (owner '${o:-none}'): if no tick is running, remove it by hand"
      exit 1
    fi
    mkdir "$GLOCK" 2>/dev/null || wait_tick "global cap lock held by another tick"
  fi
  GHELD=1
  echo "$$ $HOST" > "$GLOCK/owner"
}

global_check() {   # $1 = billing estimate of the chunk about to be submitted ("" = unknown partition weight)
  local line cap="" ub="" pfx="" pcap="" any=0
  [[ $S =~ ^([A-Za-z0-9-]+)_ ]] && pfx=${BASH_REMATCH[1]}
  while IFS= read -r line || [ -n "$line" ]; do
    [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
    if [[ $line =~ ^GLOBAL_CAP_GPUH=([0-9]+(\.[0-9]+)?)$ ]]; then cap=${BASH_REMATCH[1]}; any=1
    elif [[ $line =~ ^GLOBAL_CAP_GPUH_([A-Za-z0-9-]+)=([0-9]+(\.[0-9]+)?)$ ]]; then
      any=1; [ "${BASH_REMATCH[1]}" != "$pfx" ] || pcap=${BASH_REMATCH[2]}
    elif [[ $line =~ ^UNKNOWN_BILLING=([0-9]+)$ ]]; then ub=${BASH_REMATCH[1]}
    else report "bad line in global.env: $line"
    fi
  done < "$GLOBAL"
  [ "$any" = 1 ] || report "global.env has no GLOBAL_CAP_GPUH"
  if [ -z "$cap$pcap" ]; then
    [ "$REQUIRE_GLOBAL_CAP" = 0 ] || report "REQUIRE_GLOBAL_CAP=1 but global.env has no cap for stream $S"
    return 0
  fi
  [ -n "$1" ] || report "global cap: partition $PARTITION has no billing weight here, so the chunk cannot be counted"
  global_lock
  [ -z "$cap" ] || cap_check "$1" "$ub" "GLOBAL_CAP_GPUH" "$cap" "$SDIR"/*.log
  [ -z "$pcap" ] || cap_check "$1" "$ub" "GLOBAL_CAP_GPUH_$pfx" "$pcap" "$SDIR/${pfx}"_*.log
}

cap_check() {   # billing estimate, UNKNOWN_BILLING, cap's name, cap, then the logs it sums over
  local bill=$1 ub=$2 key=$3 cap=$4 out used res nxt over unknown left
  shift 4
  out=$(awk -v ub="$ub" -v chunk=$CHUNK_S -v nxt="$bill" -v cap="$cap" -v me="$LOG" '
    function val(p,   i) { for (i = 3; i <= NF; i++) if (index($i, p) == 1) return substr($i, length(p) + 1); return "" }
    $1 ~ /^(PREP|SUBMIT|NOSUBMIT|PLANNED|DONE|REPORT|CLEARED)$/ && $2 ~ /^unit=/ {
      k = FILENAME SUBSEP $2; last[k] = $1
      b = val("billing=")
      if (b != "" && b + 0 > top[FILENAME]) top[FILENAME] = b + 0
      if ($1 == "PREP") { e = val("billing_est="); if (e == "") e = val("billing_floor="); prep[k] = e
                         c = val("chunk_s="); len[k] = (c == "") ? 3600 : c }
      s = val("elapsed_s=")
      if (s != "" && $1 != "PREP" && $1 != "SUBMIT") {
        if (b == "") b = prep[k]
        if (b == "") b = ub
        if (b == "") unknown++
        used += b * s
      }
    }
    END {
      for (k in last) {
        if (last[k] != "PREP" && last[k] != "SUBMIT") continue
        split(k, a, SUBSEP)
        r = prep[k]
        if (top[a[1]] > r + 0) r = top[a[1]]
        if (r == "") r = ub
        if (r == "") unknown++
        res += r * ((k in len) ? len[k] : 3600)
      }
      if (top[me] > nxt + 0) nxt = top[me]     # a floor estimate can be low: never below what this stream was billed
      used /= 3600000; res /= 3600000; n = nxt * chunk / 3600000
      printf "%.4f %.4f %.4f %d %d %.4f\n", used, res, n, (used + res + n > cap + 1e-9), unknown, cap - used - res
    }' "$@") || report "global cap: cannot read the stream logs"
  read -r used res nxt over unknown left <<< "$out"
  [ "$unknown" = 0 ] || report "global cap: $unknown log entries have no billing figure: set UNKNOWN_BILLING in global.env"
  [ "$over" = 0 ] || report "global cap: billed $used + outstanding $res + this chunk $nxt GPU-h > $key=$cap: not submitting"
  if [ -z "$CAP_LEFT" ] || awk -v a="$left" -v b="$CAP_LEFT" 'BEGIN {exit !(a + 0 < b + 0)}'; then CAP_LEFT=$left; fi
  RESERVED=$res                  # the prefix cap is checked last: its own streams only
  RATE_H=$(awk -v n="$nxt" -v c="$CHUNK_S" 'BEGIN {printf "%.4f", n * 3600 / c}')
}

take_lock() {
  mkdir "$LOCKDIR" 2>/dev/null || return 1
  trap on_exit EXIT
  echo "$$ $HOST" > "$LOCKDIR/owner"
}
# Break the lock only if its owner ran on THIS host and that pid is gone. Else exit 0 (1 once it is over 30 min old).
tick_lock() {
  local o opid ohost dead
  o=$(cat "$LOCKDIR/owner" 2>/dev/null)
  read -r opid ohost <<< "$o"
  if [[ $opid =~ ^[0-9]+$ ]] && [ "$ohost" = "$HOST" ] && ! kill -0 "$opid" 2>/dev/null; then
    # rename first, then re-read: never delete a lock another tick has just taken
    dead=$LOCKDIR.dead.$$
    mv "$LOCKDIR" "$dead" 2>/dev/null || exit 0
    if [ "$(cat "$dead/owner" 2>/dev/null)" != "$o" ]; then mv "$dead" "$LOCKDIR"; exit 0; fi
    rm -f "$dead/owner"; rmdir "$dead"
    take_lock || exit 0
    echo "NOTE broke the lock of dead pid $opid on $HOST"
    return 0
  fi
  if [ -n "$(find "$LOCKDIR" -maxdepth 0 -mmin +30 2>/dev/null)" ]; then
    # not logged (the lock is not ours), but exit 1: a stream that cannot tick must raise an alert, not stall quietly
    echo "REPORT unit=- stream=$S $LOCKDIR is over 30 min old (owner '${o:-none}', this host $HOST): if no tick is running, remove it by hand"
    exit 1
  fi
  exit 0
}

read_env() {
  local k v line
  while IFS= read -r line || [ -n "$line" ]; do
    [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
    [[ $line =~ ^([A-Z_0-9]+)=(.*)$ ]] || report "bad line in $S.env: $line"
    k=${BASH_REMATCH[1]}; v=${BASH_REMATCH[2]}
    case $k in
      PARTITION|ACCOUNT|GPUS|QUEUE|MEM|CPUS|TIME|SINCE|ENABLED|GUARD_FILE|GUARD_SHA256|REQUIRE_GLOBAL_CAP|STOP_FILE) printf -v "$k" '%s' "$v" ;;
      REPO) [[ $v =~ ^/[A-Za-z0-9_./-]+$ && $v != *..* ]] || report "REPO must be an absolute path in $S.env"; REPO=$v ;;
      EXPECT_SHA) E_SHA=$v ;;
      *) report "unknown key $k in $S.env" ;;
    esac
  done < "$SDIR/$S.env"
  [[ $ENABLED =~ ^[01]$ ]] || report "ENABLED must be 0 or 1"
  [[ $REQUIRE_GLOBAL_CAP =~ ^[01]$ ]] || report "REQUIRE_GLOBAL_CAP must be 0 or 1"
  if [ "$PARTITION" = gpuA40x4 ]; then
    [[ $TIME =~ ^([1-9]|[1-3][0-9]|4[0-8]):00:00$ ]] || report "batch partition $PARTITION needs TIME=<1 to 48>:00:00 in $S.env"
    CHUNK_S=$((${BASH_REMATCH[1]} * 3600))
  else
    [[ $PARTITION =~ ^[A-Za-z0-9_-]+-interactive$ ]] || report "PARTITION missing, bad or not *-interactive in $S.env"
  fi
  [[ $ACCOUNT =~ ^[A-Za-z0-9_-]+$ ]] || report "ACCOUNT missing or bad in $S.env"
  [[ $GPUS =~ ^[1-8]$ ]] || report "GPUS must be 1-8"
  [[ -z $MEM || $MEM =~ ^[0-9]+[gG]$ ]] || report "MEM must look like 80g"
  [[ -z $CPUS || $CPUS =~ ^[0-9]+$ ]] || report "CPUS must be a number"
  [[ -z $TIME || $TIME =~ ^[0-9:]+$ ]] || report "bad TIME"
}

expand() {   # leading $W/ or $REPO/ only; no eval
  local p=$1
  case $p in
    '$W/'*) p=$W/${p#'$W/'} ;;
    '$REPO/'*) p=$REPO/${p#'$REPO/'} ;;
  esac
  printf '%s' "$p"
}
repo_path() { local p; p=$(expand "$1"); [[ $p = /* ]] || p=$REPO/$p; printf '%s' "$p"; }

check_queue() {   # validates every line; sets QUNITS
  local bad lineno=0 line id script exp cap tot chk re c rest rc
  [ -f "$QUEUE" ] || report "no queue file $QUEUE"
  bad=$(awk -F'\t' '/^[ \t]*(#|$)/ {next} { e = (NF != 7); for (i = 1; i <= NF; i++) if ($i == "") e = 1; if (e) {printf "%d ", NR} }' "$QUEUE")
  [ -z "$bad" ] || report "queue lines without 7 non-empty TAB fields: $bad"
  QUNITS=""
  while IFS= read -r line || [ -n "$line" ]; do
    lineno=$((lineno + 1))
    [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
    IFS=$'\t' read -r id script exp cap tot chk re <<< "$line"
    [[ $id =~ $UNIT_RE ]] || report "queue line $lineno: bad unit id"
    case " $QUNITS " in *" $id "*) report "queue line $lineno: unit $id twice" ;; esac
    [[ $exp = - || $exp =~ ^[A-Za-z_][A-Za-z0-9_]*=[^,]*(,[A-Za-z_][A-Za-z0-9_]*=[^,]*)*$ ]] || report "queue line $lineno: bad export vars"
    [[ $cap =~ ^[1-9][0-9]*$ ]] || report "queue line $lineno: chunk cap must be a positive integer"
    [[ $tot =~ ^[1-9][0-9]*$ ]] || report "queue line $lineno: seconds cap must be a positive integer"
    rest="$chk;"
    while [ -n "$rest" ]; do
      c=${rest%%;*}; rest=${rest#*;}
      [[ $c =~ ^(file|line):.+$ ]] || report "queue line $lineno: done check '$c' is not file:... or line:..."
    done
    grep -Eq -- "$re" <<< "" 2>/dev/null; rc=$?
    [ "$rc" -ne 2 ] || report "queue line $lineno: planned-stop regex does not compile"
    [ "$rc" -ne 0 ] || report "queue line $lineno: planned-stop regex matches an empty line"
    QUNITS="$QUNITS${QUNITS:+ }$id"
  done < "$QUEUE"
}

load_unit() {   # sets U_SCRIPT U_EXPORT U_CAP U_TOTAL U_DONE U_RE for unit $1
  local l
  l=$(awk -F'\t' -v u="$1" '$1 "" == u "" {print; exit}' "$QUEUE")
  [ -n "$l" ] || report "unit $1 has a job in the log but is not in $QUEUE"
  IFS=$'\t' read -r _ U_SCRIPT U_EXPORT U_CAP U_TOTAL U_DONE U_RE <<< "$l"
}

files_of_done() {   # the file: paths of U_DONE, one per line
  local rest="$U_DONE;" c
  while [ -n "$rest" ]; do
    c=${rest%%;*}; rest=${rest#*;}
    [[ $c != file:* ]] || { repo_path "${c#file:}"; echo; }
  done
}
done_holds() {   # $1 = .out path
  local rest="$U_DONE;" c
  while [ -n "$rest" ]; do
    c=${rest%%;*}; rest=${rest#*;}
    case $c in
      file:*) [ -e "$(repo_path "${c#file:}")" ] || return 1 ;;
      line:*) grep -qxF -- "${c#line:}" "$1" 2>/dev/null || return 1 ;;
      *) return 1 ;;
    esac
  done
}

# The last entry of unit U is PREP or SUBMIT: write its result line, or exit (WAIT / REPORT).
resolve() {
  local line last jid="" out="" t n floor a cands name since state el code tres billing info v
  load_unit "$U"
  line=$(last_line "$U"); last=${line%% *}
  [[ $line =~ \ job=([0-9]+) ]] && jid=${BASH_REMATCH[1]}
  [[ $line =~ \ out=([^ ]+) ]] && out=${BASH_REMATCH[1]}
  n=$(n_subs "$U")
  if [ -z "$jid" ]; then
    [ "$last" = PREP ] || report "the SUBMIT line has no job id"
    # cut off between sbatch and the SUBMIT line
    [[ $line =~ \ t=([0-9]+) ]] && t=${BASH_REMATCH[1]} || t=0
    [ $(($(date +%s) - t)) -ge 120 ] || wait_tick "submission less than 120 s old"
    since=$SINCE
    if [ -z "$since" ]; then
      [[ $line =~ \ time=([0-9]{4}-[0-9]{2}-[0-9]{2}) ]] || report "PREP line has no date"
      since=${BASH_REMATCH[1]}
    fi
    name=$PREFIX$U
    a=$(sacct -n -X -P --name="$name" -S "$since" -o JobID,State) || wait_tick "sacct failed, retry next tick"
    floor=$( { echo 0; grep -o ' job=[0-9]*' "$LOG" | cut -d= -f2; } | sort -n | tail -1)
    cands=$(printf '%s\n' "$a" | awk -F'|' -v f="$floor" '$1 ~ /^[0-9]+$/ && $1 + 0 > f + 0 {print $1}' | sort -n)
    jid=$(printf '%s\n' "$cands" | tail -1)
    if [ -z "$jid" ]; then
      say "NOSUBMIT unit=$U time=$(now) no job in sacct after PREP"
      return 0
    fi
    [ "$(printf '%s\n' "$cands" | grep -c .)" = 1 ] || echo "NOTE unit=$U several unlogged jobs ($(echo $cands)): taking $jid, check the others"
    n=$((n + 1))
    out=results/cloud/$name-$jid.out
    say "SUBMIT unit=$U n=$n job=$jid time=$(now) out=$out recovered_from=PREP" || { echo "REPORT unit=$U cannot write $LOG"; exit 1; }
  fi
  [ -n "$out" ] || report "job=$jid: the SUBMIT line has no out="
  a=$(sacct -X -n -P -j "$jid" -o State,ElapsedRaw,ExitCode,AllocTRES) || wait_tick "job=$jid sacct failed, retry next tick"
  IFS='|' read -r state el code tres <<< "$a"
  case "$state" in ""|PENDING|RUNNING|COMPLETING|CONFIGURING|REQUEUED|RESIZING|SUSPENDED) wait_tick "job=$jid sacct not final ('$state')" ;; esac
  [[ $el =~ ^[0-9]+$ ]] || report "job=$jid: sacct gave no elapsed time ('$state')"
  billing=""; [[ $tres =~ (^|,)billing=([0-9]+) ]] && billing=" billing=${BASH_REMATCH[2]}"
  info="n=$n job=$jid state=${state// /_} exit=$code sbatch_exit=NA elapsed_s=$el out=$out$billing"
  v=REPORT
  if [ "$state" = COMPLETED ] && [ "$code" = 0:0 ] && done_holds "$(repo_path "$out")"; then v=DONE
  elif [ "$state" = FAILED ] && [ "$code" = 75:0 ] && grep -Eq -- "$U_RE" "$(repo_path "$out")" 2>/dev/null; then v=PLANNED
  fi
  if [ "$v" = REPORT ]; then
    say "REPORT unit=$U time=$(now) $info (not done and not a planned stop: read $out; no retry)"
    exit 1
  fi
  say "$v unit=$U $info" || { echo "REPORT unit=$U cannot write $LOG"; exit 1; }
}

mkdir -p "$SDIR" || exit 1
take_lock || tick_lock
: >> "$LOG" || { echo "REPORT unit=- stream=$S cannot write $LOG"; exit 1; }

# sticky REPORT: nothing happens in this stream until it is CLEARED
blocked=0
for u in $(log_units); do
  [ "$(last_entry "$u")" = REPORT ] || continue
  last_line "$u"
  echo "REPORT unit=$u unresolved: report, then append 'CLEARED unit=$u <reason>' to $LOG once approved"
  blocked=1
done
[ "$blocked" = 0 ] || exit 1

read_env
if [ "$ENABLED" = 0 ]; then echo "HELD stream=$S ENABLED=0: nothing done"; exit 0; fi
for c in sbatch squeue sacct sha256sum; do command -v "$c" >/dev/null || report "$c not found on PATH"; done
cd "$REPO" || report "cannot cd to $REPO"
check_queue

# one outstanding job per stream
open=""
for u in $(log_units); do
  case "$(last_entry "$u")" in PREP|SUBMIT) open="$open${open:+ }$u" ;; esac
done
case "$open" in *" "*) report "several units have an unresolved job: $open" ;; esac

q=$(squeue -h -u "$ME" -o '%i %j %T') || wait_tick "squeue failed, retry next tick"
mine=$(printf '%s\n' "$q" | awk -v p="$PREFIX" 'index($2, p) == 1')
[ -z "$mine" ] || { U=${open:--}; wait_tick "in the queue: $(echo $mine)"; }

if [ -n "$open" ]; then U=$open; resolve; fi

U=-
for u in $QUNITS; do
  [ "$(last_entry "$u")" = DONE ] || { U=$u; break; }
done
if [ "$U" = - ]; then
  [ -n "$QUNITS" ] || { echo "WAIT unit=- empty queue"; exit 0; }
  units=${QUNITS// /,}
  old=$(awk -v u="units=$units" '$1 == "FINISHED" && $NF == u {k = $0} END {print k}' "$LOG")
  if [ -n "$old" ]; then echo "$old"; else say "FINISHED time=$(now) units=$units"; fi
  exit 0
fi
next=$U; U=-                          # stop file, guard and HEAD are stream-level: unit=-
if [ -n "$STOP_FILE" ] && [ -e "$(expand "$STOP_FILE")" ]; then
  report "stop file $(expand "$STOP_FILE") exists: the experiment stopped itself; not submitting"
fi
if [ -n "$GUARD_FILE" ]; then
  [ "$(sha256sum "$(expand "$GUARD_FILE")" 2>/dev/null | cut -d' ' -f1)" = "$GUARD_SHA256" ] \
    || report "guard file $GUARD_FILE changed or missing since this stream was written: is another controller running it?"
fi
if [ -n "$E_SHA" ]; then
  head_sha=$(git rev-parse HEAD) || report "git rev-parse failed"
  [ "$head_sha" = "$E_SHA" ] || report "HEAD $head_sha != EXPECT_SHA $E_SHA"
fi
U=$next
load_unit "$U"
script=$(repo_path "$U_SCRIPT")
[ -f "$script" ] || report "no script $script"
while IFS= read -r f; do
  [ -z "$f" ] || [ ! -e "$f" ] || report "$f already exists: one run only"
done <<< "$(files_of_done)"

if [[ $PARTITION = *-interactive ]]; then         # a batch partition has no single slot; this stream's own job is checked above
  jobs=$(squeue -h -u "$ME" -p "$PARTITION" -o '%i %j %T') || wait_tick "squeue failed, retry next tick"
  [ -z "$jobs" ] || wait_tick "interactive slot taken: $(echo $jobs)"
fi

n=$(n_subs "$U")
[ "$n" -lt "$U_CAP" ] || report "chunk cap $U_CAP reached, not finished"
used=$(sum_key "$U" elapsed_s)
[ $((used + CHUNK_S)) -le "$U_TOTAL" ] || report "total ${used}s + one chunk would pass ${U_TOTAL}s"
n=$((n + 1))

# billing under PriorityFlags=MAX_TRES = the largest of GPUs x gpu weight, CPUs x cpu weight, GB x mem weight
# (TRESBillingWeights from `scontrol show partition`, QR 2026-12-22; cw is per CPU x 10). billing_est when MEM and CPUS are
# both set here, else billing_floor (the job script's own --mem / --cpus-per-task may add). Exact: billing= on result lines.
est="" b=""
case $PARTITION in
  gpuA40x4-interactive) gw=1000 cw=625 mw=16 ;;
  gpuA40x4) gw=500 cw=313 mw=8 ;;          # 31.25 per CPU, rounded up
  gpuA100x4-interactive) gw=2000 cw=1250 mw=32 ;;
  gpuA100x8-interactive) gw=3000 cw=1875 mw=12 ;;
  gpuH200x8-interactive) gw=6000 cw=5000 mw=24 ;;
  *) gw="" ;;
esac
if [ -n "$gw" ]; then
  b=$((GPUS * gw))
  [ -z "$MEM" ] || [ $((${MEM%[gG]} * mw)) -le "$b" ] || b=$((${MEM%[gG]} * mw))
  [ -z "$CPUS" ] || [ $((CPUS * cw / 10)) -le "$b" ] || b=$((CPUS * cw / 10))
  if [ -n "$MEM" ] && [ -n "$CPUS" ]; then est=" billing_est=$b"; else est=" billing_floor=$b"; fi
fi

if [ -f "$GLOBAL" ]; then global_check "$b"
elif [ "$REQUIRE_GLOBAL_CAP" = 1 ]; then report "REQUIRE_GLOBAL_CAP=1 but there is no $GLOBAL"
fi

len=""; [[ $PARTITION = *-interactive ]] || len=" chunk_s=$CHUNK_S"     # also how a batch log is told from an interactive one
exports=ALL
[ "$U_EXPORT" = - ] || exports="$exports,$U_EXPORT"
[ -z "$E_SHA" ] || exports="$exports,EXPECT_SHA=$E_SHA"
[ -z "$CAP_LEFT" ] || exports="$exports,CN_RESERVED_GPUH=$RESERVED,CN_CAP_LEFT_GPUH=$CAP_LEFT,CN_GPUH_PER_H=$RATE_H"
opts=(--parsable --partition="$PARTITION" --account="$ACCOUNT" --gpus-per-node="$GPUS" --job-name="$PREFIX$U"
      --dependency=singleton --chdir="$REPO" --output="results/cloud/%x-%j.out")
[ -z "$MEM" ] || opts+=(--mem="$MEM")
[ -z "$CPUS" ] || opts+=(--cpus-per-task="$CPUS")
[ -z "$TIME" ] || opts+=(--time="$TIME")
mkdir -p "$REPO/results/cloud" || report "cannot make results/cloud"

say "START time=$(now) unit=$U script_sha256=$(sha256sum "$script" | cut -d' ' -f1) driver_sha256=$(sha256sum "$SELF" | cut -d' ' -f1)"
say "PREP unit=$U n=$n time=$(now) t=$(date +%s) used_s=$used$est$len" || { echo "REPORT unit=$U cannot write $LOG: not submitting"; exit 1; }
global_unlock
errf=$LOCKDIR.sbatch.err
jid=$(sbatch "${opts[@]}" --export="$exports" "$script" 2>"$errf")
rc=$?
err=$(head -c 300 "$errf" | tr '\n' ' '); rm -f "$errf"
jid=${jid%%;*}
if [ "$rc" -ne 0 ] || ! [[ $jid =~ ^[0-9]+$ ]]; then
  case "$err" in
    *MaxSubmitJob*) say "NOSUBMIT unit=$U time=$(now) QOS submit limit: $err"; exit 0 ;;
  esac
  report "sbatch gave no job id (exit $rc): $err; before CLEARED, check sacct --name=$PREFIX$U for a job it made anyway"
fi
say "SUBMIT unit=$U n=$n job=$jid time=$(now) used_s=$used out=results/cloud/$PREFIX$U-$jid.out"
exit 0
