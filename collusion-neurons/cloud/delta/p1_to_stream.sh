#!/bin/bash
# Express the P1 fp32 chunk run (run_p1_chunks.sh) as a stream for stream_tick.sh. Converts, does NOT switch:
# it writes <outdir>/p1.env (ENABLED=0), p1.queue and p1.log, refuses <outdir> = $W/streams, and changes nothing else.
# Usage (login node, env.sh sourced):  bash $W/stream_ctl/p1_to_stream.sh <outdir> [p1_chunks.log]
# (kept outside $REPO like stream_tick.sh: an untracked file under cloud/ fails the P1 job's clean-tree assert)
# To migrate later (not now): 1. stop the P1 Mac loop; 2. run this again (p1.env records the sha256 of p1_chunks.log and
# the stream refuses to submit if that log has changed since); 3. copy p1.log, p1.queue, then p1.env to $W/streams;
# 4. set ENABLED=1.
# The batch jobs' run time counts toward the 8 h: it is taken from sacct (or BATCH_S_8B / BATCH_S_4B) and subtracted
# from each unit's seconds cap. The 2-GPU mode is not converted.
set -uo pipefail
[ $# -ge 1 ] && [ $# -le 2 ] || { echo "usage: $0 <outdir> [p1_chunks.log]" >&2; exit 2; }
: "${W:?source cloud/delta/env.sh}" "${REPO:?}"
die() { echo "ABORT: $*" >&2; exit 1; }
OUT=$1
SRC=${2:-$REPO/results/cloud/p1_chunks.log}
ACCOUNT=${ACCT:-bkfk-delta-gpu}
[ -f "$SRC" ] || die "no $SRC"
mkdir -p "$OUT" || die "cannot make $OUT"
OUT=$(cd "$OUT" && pwd -P) || die "cannot cd $OUT"
if [ -d "$W/streams" ] && [ "$OUT" = "$(cd "$W/streams" && pwd -P)" ]; then die "refusing to write into $W/streams: this converts, it does not switch"; fi
for f in p1.env p1.queue p1.log; do [ ! -e "$OUT/$f" ] || die "$OUT/$f already exists"; done

SHA=$(sha256sum "$SRC" | cut -d' ' -f1) || die "sha256sum failed"
EXPECT=${EXPECT_SHA:-$(sed -n 's/^START .* sha=\([0-9a-f]\{40\}\) .*/\1/p' "$SRC" | tail -1)}
[[ $EXPECT =~ ^[0-9a-f]{40}$ ]] || die "no full EXPECT_SHA in the environment or in a START line of $SRC"
! grep -q ' kind=2g' "$SRC" || die "the log has 2-GPU chunks, which a stream cannot express"

batch_s() {   # $1 = preset value, $2 = batch job id
  local b
  if [ -n "$1" ]; then echo "$1"; return; fi
  b=$(sacct -X -n -P -j "$2" -o State,ElapsedRaw) || return 1
  [[ $b =~ ^CANCELLED[^\|]*\|([0-9]+)$ ]] || return 1
  echo "${BASH_REMATCH[1]}"
}
B8=$(batch_s "${BATCH_S_8B:-}" 25560859) || die "batch job 25560859 is not readably CANCELLED (or set BATCH_S_8B)"
B4=$(batch_s "${BATCH_S_4B:-}" 25560860) || die "batch job 25560860 is not readably CANCELLED (or set BATCH_S_4B)"
[[ $B8 =~ ^[0-9]+$ && $B4 =~ ^[0-9]+$ ]] || die "batch seconds must be numbers"

TMP=$(mktemp -d "$OUT/.p1conv.XXXXXX") || die "mktemp failed"
trap 'rm -rf "$TMP"' EXIT

# model= lines become unit=p1_<m>; a job-less SUBMIT (old blocking driver) takes the job id of its result line; PREP is
# dropped once something follows it; every SUBMIT gets the P1 output path.
awk '
  $2 == "model=8b" || $2 == "model=4b" {
    if ($1 == "PREP") { open[$2] = "PREP"; next }
    if ($1 !~ /^(SUBMIT|NOSUBMIT|PLANNED|DONE|REPORT|CLEARED)$/) next
    n++; line[n] = $0; open[$2] = $1
    if ($1 ~ /^(PLANNED|DONE|REPORT)$/) {
      j = ""; k = ""
      for (i = 3; i <= NF; i++) { if ($i ~ /^job=[0-9]+$/) j = substr($i, 5); if ($i ~ /^n=[0-9]+$/) k = substr($i, 3) }
      if (j != "" && k != "") res[$2, k] = j
    }
  }
  END {
    for (m in open) if (open[m] == "PREP") { print "unresolved PREP for " m > "/dev/stderr"; exit 1 }
    for (i = 1; i <= n; i++) {
      nf = split(line[i], f, " "); model = f[2]; m = substr(model, 7); s = line[i]
      if (f[1] == "SUBMIT") {
        j = ""; k = ""
        for (x = 3; x <= nf; x++) { if (f[x] ~ /^job=[0-9]+$/) j = substr(f[x], 5); if (f[x] ~ /^n=[0-9]+$/) k = substr(f[x], 3) }
        if (j == "") {
          j = res[model, k]
          if (j == "") { print "SUBMIT without a job id or result line: " line[i] > "/dev/stderr"; exit 1 }
          s = s " job=" j
        }
        s = s " out=results/cloud/cn-p1-" m "-" j ".out"
      }
      sub(/ model=(8b|4b)/, " unit=p1_" m, s)
      print s
    }
  }' "$SRC" > "$TMP/p1.log" || die "cannot convert $SRC (resolve the open chunk first)"

cat > "$TMP/p1.env" <<EOF
# written by p1_to_stream.sh from $SRC
PARTITION=gpuA40x4-interactive
ACCOUNT=$ACCOUNT
GPUS=1
EXPECT_SHA=$EXPECT
GUARD_FILE=$SRC
GUARD_SHA256=$SHA
ENABLED=0
EOF
RE='^stopped at --max-minutes after block [0-9]+/[0-9]+ of group [0-9]+/[0-9]+; run the same command to resume$'
{
  printf '# unit_id\tscript\texport\tchunk_cap\ttotal_s_cap\tdone_check\tplanned_regex\n'
  for u in "8b 7 $B8" "4b 5 $B4"; do
    read -r m cap bs <<< "$u"
    printf 'p1_%s\t$W/p1_chunks/job_p1_fp32_chunk.slurm\tMODEL=%s\t%s\t%s\tfile:results/behavior_p1audit_%s_fp32.csv;line:rows 158160\t%s\n' \
      "$m" "$m" "$cap" $((28800 - bs)) "$m" "$RE"
  done
} > "$TMP/p1.queue"
[ "$(sha256sum "$SRC" | cut -d' ' -f1)" = "$SHA" ] || die "$SRC changed during the conversion: run again"
mv "$TMP/p1.log" "$OUT/p1.log" && mv "$TMP/p1.queue" "$OUT/p1.queue" && mv "$TMP/p1.env" "$OUT/p1.env" || die "write failed"
echo "wrote $OUT/p1.env (ENABLED=0), p1.queue, p1.log from $SRC sha256 $SHA; nothing switched"
