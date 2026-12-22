#!/bin/bash
#SBATCH --job-name=cn-p1-fp32
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=80g
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons
# FALLBACK (b) for job_p1_fp32.slurm: the same asserts and the same frozen run, in 1 h chunks on the interactive A40 queue.
# Approved by Soumil in main chat (2026-12-22) without an automatic resubmit loop. The batch jobs 25560859 / 25560860 must
# be CANCELLED first, so the work never runs twice.
# Do not submit by hand: cloud/delta/run_p1_chunks.sh submits it (sbatch --wait), one chunk per call in its default
# ONE_SHOT=1 mode (gpua40x4intqos: MaxJobsPU=1, MaxSubmitPU=1). Each chunk runs --max-minutes 50 and resumes from
# results/behavior_p1audit_<m>_fp32.csv.part; output equals an uninterrupted run (frozen runner). Planned stop = exit 75 AND
# the runner's "stopped at --max-minutes ..." line; main reports each chunk before the next. Any other exit is not retried.
# Charge (Delta slurm, read 2026-12-22, QR): PriorityFlags=MAX_TRES; interactive weights GPU=1000, CPU=62.5, Mem=16 per GB;
# gpuA40x4 GPU=500, CPU=31.25, Mem=8 per GB. With --mem=80g memory dominates: billing 1280 vs 640 (sacct AllocTRES of
# 25551068/25552112/25552411), i.e. 1.28 vs 0.64 charged GPU-h per wall hour; balance hours = billing/1000 x h (sreport).
# Kill (LEDGER): any assert, non-finite LD, OOM, or cumulative 8B wall > 8 h -> report. Neither read is opened until both
# landed (A19). This job prints no values: only the CSV's sha256 and row count.
# Duplicated from job_p1_fp32.slurm (pinned, not edited); changes: partition, --time, --no-requeue, MAXMIN, time-limit
# assert, exit-75 message, and a node / driver log line (chunks run on different nodes; values unaffected).
#
# Memory (8B fp32 on a 48 GB A40, 45.0 GiB visible): weights 8.19e9 x 4 B = 30.5 GiB. KV cache = 36 layers x K,V x 8 heads
# x 128 x 4 B = 294,912 B per token, prefix cache repeated per prompt of the block. Measured on this bank (tokenizer only, QR
# G3 2026-12-22, same for the 4B and 8B tokenizers): longest prompt 317 tokens, largest block 45 prompts, largest call
# 45 x (115 prefix + 192 padded suffix) = 13,815 KV tokens = 3.8 GiB, so about 35-36 GiB with activations. The phase-0
# fp32-sdpa diagnostic (25552411) already ran a larger call on an A40: 14,064 KV tokens (48 prompts, longest 288 tokens).
# 4B (Qwen3-4B: same 36 layers x 8 KV heads x 128) has the same KV and 15 GiB of weights.
# The runner has no smaller-chunk setting (MAX_BLOCK is frozen), so an OOM is a kill, not a retune.
# Walltime: 17.15M forward tokens (--dry) at the phase-0 fp32-sdpa rate, 300,462 tokens / 252.1 s = 1,192 tok/s, is 4.0 h
# for 8B, plus per-call overhead (3,680 calls), so one 330-min attempt should finish; 4B about half.
#
# Attention and layout, from the frozen code (no flag exists or is needed):
#   sdpa:  src/behavior_p1_audit.py:314 calls C.load(name, dtype=...) with no attn_implementation; src/common.py:50 then passes
#          nothing to from_pretrained (transformers default: sdpa for Qwen3; results/cloud/phase0_8b.meta.json has
#          attn_requested null -> attn sdpa on this Delta stack).
#          Checked after the run against the manifest record.
#   sets:  src/behavior_p1_audit.py:33 MAX_BLOCK=48; :72-96 set_blocks (one block per wording set, asserted); :258-260 one
#          scorer call per block; :321 chunk=MAX_BLOCK.
#   TF32:  asserted off by the runner, src/behavior_p1_audit.py:311-313.
#
# The runner also appends to the git-tracked results/manifest.jsonl (:331-332). Copy it off and `git checkout` it before the
# next `git pull` on Delta.
set -euo pipefail
: "${MODEL:?pass --export=ALL,MODEL=8b|4b,EXPECT_SHA=<sha>}"
: "${EXPECT_SHA:?pass --export=ALL,EXPECT_SHA=<full commit sha>}"
: "${W:?source cloud/delta/env.sh before sbatch}" "${REPO:?}" "${HF_HOME:?}"
die() { echo "ABORT: $*"; exit 1; }
case "$MODEL" in
  8b) SPEC_SHA=58a29789a81d634f54c1e8797d03763eaf0ee25b3d3a1465d2a83bcd933127fd
      REV=b968826d9c46dd6066d109eabc6255188de91218; MAXMIN=50 ;;
  4b) SPEC_SHA=b80685c03e5e37b8a146d0cfb67f423054aec571f9ad6649b54aa75c668f4ef2
      REV=1cfa9a7208912126459214e8b04321603b3df60c; MAXMIN=50 ;;
  *) die "MODEL=$MODEL is not 8b or 4b" ;;
esac
# A chunk is 1 h for either model; fail closed if the job's limit is anything else.
TL=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %l) || die "squeue failed: cannot verify the time limit"
[ "$TL" = "1:00:00" ] || die "time limit is $TL, must be 1:00:00"
unset ENV ALLOW_CPU_MODEL
cd "$REPO"
# (git pull is done on the login node before sbatch; compute nodes may lack GitHub access)
HEAD_SHA=$(git rev-parse HEAD)
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || die "code sha $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"
DIRTY=$(git status --porcelain -- src data cloud)
[ -z "$DIRTY" ] || die "uncommitted changes in src/data/cloud: $DIRTY"
echo "code sha $HEAD_SHA model $MODEL job ${SLURM_JOB_ID:?}"

OUT=results/behavior_p1audit_${MODEL}_fp32.csv     # the Mac replication is results/behavior_p1audit_${MODEL}.csv
[ ! -e "$OUT" ] || die "$OUT already exists: one run only"

# Freeze: the queue spec, found by its sha256, then exactly its own sha checks. The Mac runner rewrites the spec when it starts
# and ends a job (adds started/commit/pid/exit fields, moves it to running/ then done/) and commits that, so at a later
# EXPECT_SHA no working-tree copy may still have the frozen bytes. Look in the tree first, then in every version of the
# file in HEAD's history (QR G3 2026-12-22).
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

set +u; module reset
module load pytorch-conda; set -u
source "$W/venv/bin/activate"
python3 - "$MODEL" "$REV" <<'PY'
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
# Chunks may land on different gpub nodes, mid rolling reboot (most gpub nodes: DRAIN, "Reboot ASAP" since 2026-12-16): log each.
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1) || DRV=unknown
echo "node $(hostname) driver ${DRV:-unknown}"

# Node-local GPU lock, as in src/phase0_port.py. The frozen runner has no option for it, so set gpulock.LOCK in-process and
# then run the unmodified file as __main__ with the same argv. sys.path[0] ("" under -c, i.e. the cwd) becomes src/, as for
# `python3 src/behavior_p1_audit.py`, so the cwd cannot shadow a module (QR G3 2026-12-22).
LAUNCH='import os, sys, runpy
assert sys.path[0] == "", sys.path[:1]
sys.path[0] = os.path.abspath("src")
import gpulock
gpulock.LOCK = "/tmp/cn-gpu-%s.lock" % os.environ["SLURM_JOB_ID"]
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")'
rc=0
srun python3 -u -c "$LAUNCH" src/behavior_p1_audit.py "$MODEL" --dtype float32 --tag fp32 --max-minutes "$MAXMIN" || rc=$?
if [ "$rc" -eq 75 ]; then
  echo "NOT FINISHED (exit 75): a planned stop only if the runner printed its --max-minutes line; report, then re-run run_p1_chunks.sh"
  exit 75
fi
[ "$rc" -eq 0 ] || die "runner exit $rc (.part kept; do not retry without reading the error)"

# No interim look: file hash and row count only.
sha256sum "$OUT"
ROWS=$(python3 -c 'import csv,sys; print(sum(1 for _ in csv.reader(open(sys.argv[1], newline=""))) - 1)' "$OUT")
echo "rows $ROWS"
[ "$ROWS" -eq 158160 ] || die "row count $ROWS != 158160"
python3 - "$(basename "$OUT")" <<'PY' || die "manifest does not record float32 + sdpa: do not use this CSV before reporting"
import json, sys
recs = [r for r in map(json.loads, open("results/manifest.jsonl")) if r.get("step") == "behavior_p1_audit" and r.get("out") == sys.argv[1]]
got = recs[-1]["loaded"]
print("loaded", got["dtype"], got["attn"], got["device"], got["revision"])
assert (got["dtype"], got["attn"]) == ("float32", "sdpa")
PY
