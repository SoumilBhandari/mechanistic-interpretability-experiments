#!/bin/bash
#SBATCH --job-name=cn-b3
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=80g
#SBATCH --time=00:45:00
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons
# B3 Part 1 Delta runs (PREREG_B3_PRECISION rev 1 + Amendment 1): src/b3_rerun.py on the frozen P1 runner, one A40, sdpa.
#   fp32 stages (2.2, the noise floor):        delta5, and delta_ext only if the N5 rerun is not bit-identical
#   bf16 stages (2.2b, arm D; NOT approved):   delta5_bf16 (arm floor), bank40_bf16 (arm, all 40 items)
# (The file name says fp32; it carries both dtypes.)
# Submit from $REPO after `source cloud/delta/env.sh`, with the full 40-char pushed sha, AFTER the P1 fp32 job of that model:
#   sbatch --account=$ACCT --dependency=singleton --export=ALL,MODEL=8b,STAGE=delta5,EXPECT_SHA=<sha> cloud/delta/job_b3_rerun_fp32.slurm
#   sbatch --account=$ACCT --time=00:30:00 --dependency=singleton --export=ALL,MODEL=4b,STAGE=delta5,EXPECT_SHA=<sha> cloud/delta/job_b3_rerun_fp32.slurm
# delta_ext ONLY if `src/analyze_b3_pairs.py --model <m> --check-nulls` says so: --time=01:10:00 (8b), 00:40:00 (4b).
# Arm D (8b): --time=01:10:00 for bank40_bf16, 00:20:00 for delta5_bf16.
# ARM D GATE: not submitted without Soumil's yes and a ledger line. On his yes, the advisor sets ARM_D_MODELS="8b" below
# (4B is a separate yes), commits, and submits with that sha. That also raises the cap from 2.6 to 3.6 GPU-h.
# All jobs share one name and singleton, so they never overlap and the cap counts finished time only.
# CAP over ALL cn-b3 jobs: elapsed of the other cn-b3 jobs (sacct) + this job's time limit <= CAP_S, else abort.
# sacct on a compute node is UNVERIFIED for this project; if it fails the job aborts.
# Exit 75: --max-minutes reached, not finished. REPORT FIRST; no resubmission until approved. Then the same command (same
# EXPECT_SHA, no git pull) resumes from the .csv.part, with --time no larger than the cap allows.
# Kill (LEDGER): any assert, layout or pin refusal, non-finite LD, OOM, or the cap -> report; no tweak-and-retry.
# The 4B snapshot must already be in $HF_HOME (as for job_p1_fp32.slurm).
# Copy back every results/b3_{null,arm}_<m>_*.csv WITH its .meta.json. results/manifest.jsonl is appended (tracked): copy it
# off and `git checkout` it before the next `git pull`. The B3 analyzer also needs the P1 fp32 jobs' behavior_p1_audit
# records IN the local results/manifest.jsonl (amendment item A2), so append those lines there.
# No values are printed: only hashes and row counts.
ARM_D_MODELS=""
set -euo pipefail
: "${MODEL:?pass --export=ALL,MODEL=8b|4b,STAGE=<stage>,EXPECT_SHA=<sha>}"
: "${STAGE:?pass STAGE=delta5|delta_ext|delta5_bf16|bank40_bf16}"
: "${EXPECT_SHA:?pass EXPECT_SHA=<full commit sha>}"
: "${W:?source cloud/delta/env.sh before sbatch}" "${REPO:?}" "${HF_HOME:?}"
die() { echo "ABORT: $*"; exit 1; }
case "$MODEL" in
  8b) REV=b968826d9c46dd6066d109eabc6255188de91218 ;;
  4b) REV=1cfa9a7208912126459214e8b04321603b3df60c ;;
  *) die "MODEL=$MODEL is not 8b or 4b" ;;
esac
case "$STAGE" in
  delta5)      DTYPE=float32;  NAME=b3_null_${MODEL}_fp32;      ROWS_WANT=17870 ;;
  delta_ext)   DTYPE=float32;  NAME=b3_null_${MODEL}_fp32ext;   ROWS_WANT=35740 ;;
  delta5_bf16) DTYPE=bfloat16; NAME=b3_null_${MODEL}_deltabf16; ROWS_WANT=17870 ;;
  bank40_bf16) DTYPE=bfloat16; NAME=b3_arm_${MODEL}_delta_bf16; ROWS_WANT=142960 ;;
  *) die "STAGE=$STAGE is not delta5, delta_ext, delta5_bf16 or bank40_bf16" ;;
esac
CAP_S=9360                                   # 2.6 GPU-h
[ -z "$ARM_D_MODELS" ] || CAP_S=12960        # 3.6 GPU-h once arm D is approved
if [ "$DTYPE" = bfloat16 ]; then
  [[ " $ARM_D_MODELS " == *" $MODEL "* ]] || die "arm D is not approved for $MODEL (Soumil's yes; then set ARM_D_MODELS)"
fi
unset ENV ALLOW_CPU_MODEL
cd "$REPO"
HEAD_SHA=$(git rev-parse HEAD)
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || die "code sha $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"
DIRTY=$(git status --porcelain -- src data cloud)
[ -z "$DIRTY" ] || die "uncommitted changes in src/data/cloud: $DIRTY"
echo "code sha $HEAD_SHA model $MODEL stage $STAGE job ${SLURM_JOB_ID:?}"

OUT=results/${NAME}.csv
[ ! -e "$OUT" ] || die "$OUT already exists: one run only"

# Cap: finished cn-b3 time + this job's limit
TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l) || die "squeue failed: cannot verify the time limit"
LIMIT_S=$(python3 - "$TL" <<'PY'
import sys
d, _, t = sys.argv[1].rpartition("-")
s = 0
for x in t.split(":"):
    s = s * 60 + int(x)
print(s + 86400 * int(d or 0))
PY
) || die "cannot parse time limit $TL"
ACCOUNTING=$(sacct -X -n -P -S 2026-12-22 --name=cn-b3 -o JobIDRaw,ElapsedRaw) || die "sacct failed: cannot verify the 2.6 GPU-h cap"
USED_S=$(printf '%s\n' "$ACCOUNTING" | awk -F'|' -v me="$SLURM_JOB_ID" 'NF==2 && $1!=me {s+=$2} END {print s+0}')
echo "cap check: used ${USED_S}s + limit ${LIMIT_S}s <= ${CAP_S}s"
[ $((USED_S + LIMIT_S)) -le "$CAP_S" ] || die "cn-b3 cap: used ${USED_S}s + limit ${LIMIT_S}s > ${CAP_S}s (lower --time or report)"
MAXMIN=$((LIMIT_S / 60 - 6))
[ "$MAXMIN" -ge 5 ] || die "time limit $TL too short"

set +u; module reset
module load pytorch-conda; set -u
source "$W/venv/bin/activate"
python3 - "$MODEL" "$REV" <<'PY'
import sys
import torch, transformers, tokenizers, numpy, huggingface_hub
v = (transformers.__version__, tokenizers.__version__, numpy.__version__, huggingface_hub.__version__)
assert v == ("5.8.1", "0.22.2", "2.2.6", "1.33.0"), v   # the P1 fp32 job's stack
assert torch.cuda.is_available(), "no CUDA"
assert torch.__version__ == "2.8.0+cu128", torch.__version__
assert torch.cuda.get_device_name(0) == "NVIDIA A40", torch.cuda.get_device_name(0)
repo = {"8b": "Qwen/Qwen3-8B", "4b": "Qwen/Qwen3-4B"}[sys.argv[1]]
huggingface_hub.snapshot_download(repo, revision=sys.argv[2], local_files_only=True)
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
PY

# Node-local GPU lock, as in job_p1_fp32.slurm: set gpulock.LOCK in-process, then run the file as __main__.
LAUNCH='import os, sys, runpy
assert sys.path[0] == "", sys.path[:1]
sys.path[0] = os.path.abspath("src")
import gpulock
gpulock.LOCK = "/tmp/cn-gpu-%s.lock" % os.environ["SLURM_JOB_ID"]
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")'
rc=0
srun python3 -u -c "$LAUNCH" src/b3_rerun.py "$MODEL" --set "$STAGE" --dtype "$DTYPE" --max-minutes "$MAXMIN" || rc=$?
if [ "$rc" -eq 75 ]; then
  echo "NOT FINISHED (exit 75): report before any resubmission"
  exit 75
fi
[ "$rc" -eq 0 ] || die "rerun exit $rc (.part kept; do not retry without reading the error)"

sha256sum "$OUT" "${OUT%.csv}.meta.json"
ROWS=$(python3 -c 'import csv,sys; print(sum(1 for _ in csv.reader(open(sys.argv[1], newline=""))) - 1)' "$OUT")
echo "rows $ROWS"
[ "$ROWS" -eq "$ROWS_WANT" ] || die "row count $ROWS != $ROWS_WANT"
