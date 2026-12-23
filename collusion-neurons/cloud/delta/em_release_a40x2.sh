#!/bin/bash
# Writes the marker that em_a40x2.env's GUARD_FILE asks for. Login node, after `source cloud/delta/env.sh`, run by hand by
# main once F1 stage 0 is over. Refuses while any s1pilot or f1_* stream is unfinished. It does not enable the stream.
#   bash cloud/delta/em_release_a40x2.sh [--not-needed f1_s0fb] [--not-needed f1_s0fk]
# Finished = the stream's log has a FINISHED line and no job of it is queued. s1pilot and f1_s0 are always required. The
# conditional streams f1_s0fb / f1_s0fk may be named --not-needed (the F1 DECISION did not ask for them); that is refused
# if the stream ever submitted a job. Every other f1_*.env in $W/streams must be finished too.
set -uo pipefail
: "${W:?source cloud/delta/env.sh}"
SDIR=$W/streams
die() { echo "NOT RELEASED: $*"; exit 1; }
skip=" "
while [ $# -gt 0 ]; do
  case "$1 ${2:-}" in
    "--not-needed f1_s0fb"|"--not-needed f1_s0fk") skip="$skip$2 "; shift 2 ;;
    *) die "usage: $0 [--not-needed f1_s0fb] [--not-needed f1_s0fk]" ;;
  esac
done
q=$(squeue -h -u "$(id -un)" -o '%j') || die "squeue failed"
! grep -Eq '^cns\.(s1pilot|f1_[A-Za-z0-9_-]*)\.' <<< "$q" || die "an s1pilot or f1_* job is in the queue"
streams="s1pilot f1_s0 f1_s0fb f1_s0fk"
for f in "$SDIR"/f1_*.env; do
  [ -f "$f" ] || continue
  s=${f##*/}; s=${s%.env}
  case " $streams " in *" $s "*) ;; *) streams="$streams $s" ;; esac
done
for s in $streams; do
  log=$SDIR/$s.log
  case "$skip" in *" $s "*)
    ! grep -q '^SUBMIT ' "$log" 2>/dev/null || die "$s was named --not-needed but has submitted jobs"
    continue ;;
  esac
  grep -q '^FINISHED ' "$log" 2>/dev/null || die "$s has no FINISHED line in $log"
  # a unit added or a REPORT after the last FINISHED line makes the stream unfinished again
  last=$(awk '$1 ~ /^(PREP|SUBMIT|NOSUBMIT|PLANNED|DONE|REPORT|CLEARED|FINISHED)$/ {k = $1} END {print k}' "$log")
  [ "$last" = FINISHED ] || die "$s: the last entry of $log is $last, not FINISHED"
done
printf 'F1_STAGE0_DONE\n' > "$SDIR/em_a40x2.release.tmp.$$" && mv "$SDIR/em_a40x2.release.tmp.$$" "$SDIR/em_a40x2.release" \
  || die "cannot write the marker"
echo "released: $SDIR/em_a40x2.release (checked: $streams; not needed:$skip). Now set ENABLED=1 in $SDIR/em_a40x2.env."
