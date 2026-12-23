#!/bin/bash
# cloud/delta/em_release_a40x2.sh on stubs (QR re-G3 2026-12-23): no Slurm, no Delta. A fake squeue on PATH, a temp $W.
# Checks: the marker is written only when s1pilot, f1_s0, f1_s0fb, f1_s0fk and every other f1_*.env stream end in FINISHED
# and none is queued; its sha256 is em_a40x2.env's GUARD_SHA256; --not-needed works only for a stream that never submitted.
#   bash tests/test_em_release_a40x2.sh
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
REL=$HERE/cloud/delta/em_release_a40x2.sh
WANT=$(sed -n 's/^GUARD_SHA256=//p' "$HERE/cloud/delta/streams_effect_map/em_a40x2.env")
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin"
cat > "$T/bin/squeue" <<'EOF'
#!/bin/bash
printf '%s' "${SQ_OUT:-}"
exit "${SQ_RC:-0}"
EOF
chmod +x "$T/bin/squeue"
fail=0
fin() { printf 'PREP unit=a n=1\nSUBMIT unit=a n=1 job=1\nDONE unit=a n=1\nFINISHED time=t units=a\n' > "$W/streams/$1.log"; }
case_() {   # name, expect (released|refused), then the release script's arguments
  local name=$1 want=$2 out got
  shift 2
  out=$(PATH="$T/bin:$PATH" bash "$REL" "$@" 2>&1)
  if [ -f "$W/streams/em_a40x2.release" ]; then got=released; else got=refused; fi
  if [ "$got" = "$want" ]; then echo "ok $name ($got)"; else echo "FAIL $name: $got, want $want: $out"; fail=1; fi
  if [ "$got" = released ]; then
    s=$( (sha256sum "$W/streams/em_a40x2.release" 2>/dev/null || shasum -a 256 "$W/streams/em_a40x2.release") | cut -d' ' -f1)
    [ "$s" = "$WANT" ] || { echo "FAIL $name: marker sha $s != GUARD_SHA256 $WANT"; fail=1; }
  fi
  rm -f "$W/streams/em_a40x2.release"
}
fresh() { export W=$T/w$1; mkdir -p "$W/streams"; unset SQ_OUT SQ_RC; }

fresh 1; case_ no_logs refused
fresh 2; for s in s1pilot f1_s0 f1_s0fb f1_s0fk; do fin $s; done; case_ all_finished released
fresh 3; for s in s1pilot f1_s0 f1_s0fb f1_s0fk; do fin $s; done; echo "PREP unit=b n=1" >> "$W/streams/f1_s0fb.log"
case_ unit_after_finished refused
fresh 4; for s in s1pilot f1_s0 f1_s0fb f1_s0fk; do fin $s; done; echo "REPORT unit=a x" >> "$W/streams/f1_s0.log"
case_ report_after_finished refused
fresh 5; for s in s1pilot f1_s0 f1_s0fb f1_s0fk; do fin $s; done; export SQ_OUT=$'cns.f1_s0.a\n'
case_ f1_job_queued refused
fresh 6; for s in s1pilot f1_s0 f1_s0fb f1_s0fk; do fin $s; done; export SQ_OUT=$'cns.em_a100.run_qwen8b\n'
case_ other_job_queued released
fresh 7; for s in s1pilot f1_s0 f1_s0fb f1_s0fk; do fin $s; done; export SQ_RC=1
case_ squeue_fails refused
fresh 8; for s in s1pilot f1_s0; do fin $s; done
case_ conditional_missing refused
case_ not_needed_both released --not-needed f1_s0fb --not-needed f1_s0fk
echo "SUBMIT unit=a n=1 job=1" > "$W/streams/f1_s0fk.log"
case_ not_needed_but_submitted refused --not-needed f1_s0fb --not-needed f1_s0fk
case_ not_needed_s1pilot_refused refused --not-needed s1pilot
fresh 9; for s in s1pilot f1_s0 f1_s0fb f1_s0fk; do fin $s; done; touch "$W/streams/f1_s1.env"
case_ other_f1_stream_unfinished refused
fin f1_s1; case_ other_f1_stream_finished released
[ "$fail" = 0 ] && echo "ALL PASS" || { echo "FAILED"; exit 1; }
