#!/bin/bash
#SBATCH --job-name=cn-p1-2g
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --mem=160g
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons
# VARIANT of job_p1_fp32_chunk.slurm (DESIGN_DELTA_LOOP.md): one interactive job runs P1_MODELS (8b+4b) side by side, one
# srun step per model with its own GPU, each with its own checkpoint. NOT G3'd; used when INTERACTIVE_MAX_GPUS >= 2.
# Do not submit by hand: run_p1_chunks.sh TICK mode submits it, and overrides --gpus-per-node / --cpus-per-task / --mem
# (1, 8, 80g when only one model is left).
# Per model the python command is that of job_p1_fp32_chunk.slurm (same pins, spec checks, flags). Differences:
#   - one `srun --gpus=1 --exclusive --immediate=120` step per model, 8 CPUs and 80g each; each process sees its GPU as cuda:0 (torch
#     numbers the visible GPUs from 0), and meta.json records device "cuda:0" + "NVIDIA A40", so a .part checkpoint written
#     by the 1-GPU job resumes here and the other way round. Concurrency of the two steps UNVERIFIED on Delta: see
#     p1_controller.env before setting INTERACTIVE_MAX_GPUS=2
#   - GPU lock file per model (the two processes would refuse each other on one)
#   - --max-minutes is MAXMIN_8B / MAXMIN_4B, set by the controller from measured chunk overhead (45..54), not the fixed 50
# Output of model m: results/cloud/cn-p1-2g-<job>.<m>.out, ending "model_exit <rc>". Job exit: 0 all finished; 75 each
# model finished or made a planned stop; 1 anything else.
set -euo pipefail
: "${P1_MODELS:?pass --export=ALL,P1_MODELS=8b+4b,MAXMIN_8B=<min>,MAXMIN_4B=<min>,EXPECT_SHA=<sha>}"
: "${EXPECT_SHA:?}" "${W:?source cloud/delta/env.sh before sbatch}" "${REPO:?}" "${HF_HOME:?}"
die() { echo "ABORT: $*"; exit 1; }
case "$P1_MODELS" in 8b|4b|8b+4b) ;; *) die "P1_MODELS=$P1_MODELS is not 8b, 4b or 8b+4b" ;; esac
MODELS=(${P1_MODELS//+/ })
maxmin_of() { case "$1" in 8b) echo "${MAXMIN_8B:-}" ;; 4b) echo "${MAXMIN_4B:-}" ;; esac; }
for m in "${MODELS[@]}"; do
  v=$(maxmin_of "$m")
  [[ $v =~ ^[0-9]+$ ]] && [ "$v" -ge 45 ] && [ "$v" -le 54 ] || die "max-minutes for $m is '$v', not in 45..54"
done
pins() {   # sets SPEC_SHA REV for model $1
  case "$1" in
    8b) SPEC_SHA=58a29789a81d634f54c1e8797d03763eaf0ee25b3d3a1465d2a83bcd933127fd
        REV=b968826d9c46dd6066d109eabc6255188de91218 ;;
    4b) SPEC_SHA=b80685c03e5e37b8a146d0cfb67f423054aec571f9ad6649b54aa75c668f4ef2
        REV=1cfa9a7208912126459214e8b04321603b3df60c ;;
  esac
}
TL=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %l) || die "squeue failed: cannot verify the time limit"
[ "$TL" = "1:00:00" ] || die "time limit is $TL, must be 1:00:00"
unset ENV ALLOW_CPU_MODEL
cd "$REPO"
HEAD_SHA=$(git rev-parse HEAD)
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || die "code sha $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"
DIRTY=$(git status --porcelain -- src data cloud)
[ -z "$DIRTY" ] || die "uncommitted changes in src/data/cloud: $DIRTY"
echo "code sha $HEAD_SHA models $P1_MODELS maxmin_8b ${MAXMIN_8B:-none} maxmin_4b ${MAXMIN_4B:-none} job $SLURM_JOB_ID"

freeze() {   # the freeze check of job_p1_fp32_chunk.slurm for MODEL=$1 (same lines)
local MODEL=$1 SPEC FOUND f d b CHECKS
pins "$MODEL"
OUT=results/behavior_p1audit_${MODEL}_fp32.csv
[ ! -e "$OUT" ] || die "$OUT already exists: one run only"
SPEC=/tmp/cn-p1-spec-${MODEL}-${SLURM_JOB_ID}.json
FOUND=""
for d in held pending running done failed; do
  f=queue/$d/p1_audit_${MODEL}.json
  if [ -f "$f" ] && echo "$SPEC_SHA  $f" | sha256sum -c --status; then cp "$f" "$SPEC"; FOUND=$f; break; fi
done
if [ -z "$FOUND" ]; then
  for b in $(git log --format= --raw --no-abbrev HEAD -- "queue/*/p1_audit_${MODEL}.json" | awk '{print $3; print $4}' | sort -u); do
    [ "$b" != 0000000000000000000000000000000000000000 ] || continue
    if [ "$(git cat-file blob "$b" | sha256sum | cut -d' ' -f1)" = "$SPEC_SHA" ]; then
      git cat-file blob "$b" > "$SPEC"; FOUND="git blob $b"; break
    fi
  done
fi
[ -n "$FOUND" ] || die "no queue/*/p1_audit_${MODEL}.json with sha256 $SPEC_SHA in the tree or in HEAD's history"
echo "$SPEC_SHA  $SPEC" | sha256sum -c --status || die "spec copy $SPEC does not hash to $SPEC_SHA"
echo "spec $FOUND $SPEC_SHA"
CHECKS=$(python3 - "$SPEC" "$MODEL" <<'PY'
import json, sys
head, sep, tail = json.load(open(sys.argv[1]))["cmd"].rpartition(" && .venv/bin/python ")
assert sep and tail == f"src/behavior_p1_audit.py {sys.argv[2]}", tail
assert "shasum -a 256 -c" in head
print(head)
PY
) || die "could not parse the spec cmd"
if ! command -v shasum >/dev/null; then       # same check with coreutils
  shasum() { [ "$*" = "-a 256 -c" ] || return 2; sha256sum -c; }
fi
( eval "$CHECKS" ) || die "freeze sha check failed"
}
for m in "${MODELS[@]}"; do freeze "$m"; done

set +u; module reset
module load pytorch-conda; set -u
source "$W/venv/bin/activate"
for m in "${MODELS[@]}"; do
pins "$m"
python3 - "$m" "$REV" <<'PY'
import sys
import torch, transformers, tokenizers, numpy, huggingface_hub
v = (transformers.__version__, tokenizers.__version__, numpy.__version__, huggingface_hub.__version__)
assert v == ("5.8.1", "0.22.2", "2.2.6", "1.33.0"), v  # numpy from Delta module (Python 3.11 cannot take 2.5.5)
assert torch.cuda.is_available(), "no CUDA"
assert torch.__version__ == "2.8.0+cu128", torch.__version__  # the stack phase 0 validated (fp32 sdpa = eager); QR G3
assert torch.cuda.get_device_name(0) == "NVIDIA A40", torch.cuda.get_device_name(0)
repo = {"8b": "Qwen/Qwen3-8B", "4b": "Qwen/Qwen3-4B"}[sys.argv[1]]
huggingface_hub.snapshot_download(repo, revision=sys.argv[2], local_files_only=True)
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
PY
done
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1) || DRV=unknown
echo "node $(hostname) driver ${DRV:-unknown}"

LAUNCH='import os, sys, runpy
assert sys.path[0] == "", sys.path[:1]
sys.path[0] = os.path.abspath("src")
import gpulock
sys.argv = sys.argv[1:]
gpulock.LOCK = "/tmp/cn-gpu-%s-%s.lock" % (os.environ["SLURM_JOB_ID"], sys.argv[1])   # one per model
runpy.run_path(sys.argv[0], run_name="__main__")'

finish_checks() {   # after a runner exit 0: hash, row count, manifest record. No interim look.
  local OUT=$1 ROWS
  sha256sum "$OUT" || return 1
  ROWS=$(python3 -c 'import csv,sys; print(sum(1 for _ in csv.reader(open(sys.argv[1], newline=""))) - 1)' "$OUT") || return 1
  echo "rows $ROWS"
  [ "$ROWS" -eq 158160 ] || { echo "ABORT: row count $ROWS != 158160"; return 1; }
python3 - "$(basename "$OUT")" <<'PY' || { echo "ABORT: manifest does not record float32 + sdpa: do not use this CSV before reporting"; return 1; }
import json, sys
recs = [r for r in map(json.loads, open("results/manifest.jsonl")) if r.get("step") == "behavior_p1_audit" and r.get("out") == sys.argv[1]]
got = recs[-1]["loaded"]
print("loaded", got["dtype"], got["attn"], got["device"], got["revision"])
assert (got["dtype"], got["attn"]) == ("float32", "sdpa")
PY
}
run_model() {   # $1 = model
  local rc=0 MODEL=$1 MAXMIN
  MAXMIN=$(maxmin_of "$MODEL")
  echo "model $MODEL maxmin $MAXMIN job $SLURM_JOB_ID node $(hostname)"
  # --gpus=1, not --gres=gpu:1: inside the allocation srun reads the job's SLURM_GPUS_PER_NODE=2 as --gpus-per-node=2
  # unless --gpus is given (srun(1), Slurm 25.11 on Delta). --immediate=120: a step that cannot start within 2 min (the steps would
  # run one after the other) fails now, as a REPORT, instead of starting late and hitting the 1 h limit (QR G3 2026-12-22).
  srun --ntasks=1 --gpus=1 --exclusive --immediate=120 --cpus-per-task=8 --mem=80g python3 -u -c "$LAUNCH" src/behavior_p1_audit.py "$MODEL" --dtype float32 --tag fp32 --max-minutes "$MAXMIN" || rc=$?
  if [ "$rc" -eq 0 ]; then
    finish_checks "results/behavior_p1audit_${MODEL}_fp32.csv" || rc=1
  elif [ "$rc" -eq 75 ]; then
    echo "NOT FINISHED (exit 75): a planned stop only if the runner printed its --max-minutes line"
  else
    echo "ABORT: runner exit $rc (.part kept; do not retry without reading the error)"
  fi
  echo "model_exit $rc"
  return "$rc"
}
PIDS=()
for i in "${!MODELS[@]}"; do
  run_model "${MODELS[i]}" > "results/cloud/cn-p1-2g-$SLURM_JOB_ID.${MODELS[i]}.out" 2>&1 &
  PIDS[i]=$!
done
final=0
for i in "${!MODELS[@]}"; do
  rc=0; wait "${PIDS[i]}" || rc=$?
  echo "model ${MODELS[i]} exit $rc"
  case "$rc" in
    0) ;;
    75) [ "$final" -eq 1 ] || final=75 ;;
    *) final=1 ;;
  esac
done
exit "$final"
