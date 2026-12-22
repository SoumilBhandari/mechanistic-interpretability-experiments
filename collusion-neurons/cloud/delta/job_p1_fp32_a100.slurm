#!/bin/bash
#SBATCH --job-name=cn-p1-fp32
#SBATCH --partition=gpuA100x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=80g
#SBATCH --time=06:00:00
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons
# FALLBACK (c') for job_p1_fp32.slurm: the same frozen run on one A100 (gpuA100x8). UNUSED UNTIL SOUMIL APPROVES.
# CHARGE FACTOR on gpuA100x8 is UNCONFIRMED for this allocation (NCSA running_jobs page, read 2026-12-22, lists 1.5;
# gpuA40x4 0.5). Check before use.
# THIS CHANGES THE REGISTERED HARDWARE (A15/A19: 1 x A40): a PINS_P1.md note is required first, and B3 pair M becomes
# "Mac bf16 vs Delta fp32 A100". The frozen B3 analyzer and b3_rerun.py REFUSE an A100 file (NVIDIA A40 is pinned), and
# the P1 read specs require that B3 file to be unchanged. Do not use this run before that is settled by amendment.
# The batch jobs 25560859 / 25560860 must be CANCELLED first. A .part written on an A40 is refused by the runner
# (device_name differs): move it away and report; A40 and A100 rows are never mixed in one CSV.
# The output keeps the registered name results/behavior_p1audit_<m>_fp32.csv; only its device column says A100.
# Submit from $REPO after `source cloud/delta/env.sh` (the file must be in the EXPECT_SHA commit, or be kept outside $REPO,
# else the dirty-tree assert fires):
#   sbatch --account=$ACCT --job-name=cn-p1-8b --dependency=singleton --export=ALL,MODEL=8b,EXPECT_SHA=<sha> <path>/job_p1_fp32_a100.slurm
#   sbatch --account=$ACCT --job-name=cn-p1-4b --time=04:00:00 --dependency=singleton --export=ALL,MODEL=4b,EXPECT_SHA=<sha> <path>/job_p1_fp32_a100.slurm
# Duplicated from job_p1_fp32.slurm (pinned, not edited); changes: partition, GPU-name pin, TF32 preflight lines.
# RESUME: exit code 75 means "--max-minutes reached, not finished". REPORT FIRST (advisor rule 2026-12-22): no resubmission
# until the overrun is reported and approved. Then run the SAME sbatch command again, same EXPECT_SHA, without
# `git pull` and without touching results/behavior_p1audit_<m>_fp32.csv.part. singleton stops two same-model jobs sharing a .part.
# Kill (LEDGER): any assert, non-finite LD, OOM, or cumulative 8B wall > 8 h -> report; no tweak-and-retry without an amendment.
# The 8 h cap is enforced by hand at resubmission: sum Elapsed of the earlier attempts
# (`sacct -X -n --name=cn-p1-8b -o JobID,State,Elapsed`) and add `--time=<8 h minus that sum>` to the resubmit; if nothing is
# left, do not resubmit. That attempt ending in TIMEOUT is the kill (the .part survives, but the run is reported, not resumed).
# Neither read is opened until both landed (A19). This job prints no values: only the CSV's sha256 and row count.
#
# Memory: NCSA's architecture page (read 2026-12-22) gives 40 GB for the A100 in gpuA100x8 (README.md says 80 GB for
# gpuA100x4: the page disagrees). The A40 estimate is about 35-36 GiB with activations, so the margin on a 40 GB card is
# small (ESTIMATE; no A100 run has been made). The runner has no smaller-chunk setting: an OOM is a kill, not a retune.
# Walltime limits are the A40 job's; A100 speed on this run is unmeasured.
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
      REV=b968826d9c46dd6066d109eabc6255188de91218; MAXMIN=330 ;;
  4b) SPEC_SHA=b80685c03e5e37b8a146d0cfb67f423054aec571f9ad6649b54aa75c668f4ef2
      REV=1cfa9a7208912126459214e8b04321603b3df60c; MAXMIN=210 ;;   # 4B: 4 h limit (advisor 2026-12-22), 30 min margin
  *) die "MODEL=$MODEL is not 8b or 4b" ;;
esac
# 4B must be submitted with --time=04:00:00 (advisor 2026-12-22); fail closed if the job's limit is anything else.
if [ "$MODEL" = 4b ]; then
  TL=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %l) || die "squeue failed: cannot verify the 4B time limit"
  [ "$TL" = "4:00:00" ] || die "4B time limit is $TL, must be 4:00:00 (pass --time=04:00:00)"
fi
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
import re
assert re.fullmatch(r"NVIDIA A100-(SXM4|PCIE)-(40|80)GB", torch.cuda.get_device_name(0)), torch.cuda.get_device_name(0)  # exact string unseen on Delta
assert torch.backends.cuda.matmul.allow_tf32 is False, "cuda.matmul.allow_tf32 is on"
print("tf32 matmul", torch.backends.cuda.matmul.allow_tf32, "cudnn", torch.backends.cudnn.allow_tf32,
      "precision", torch.get_float32_matmul_precision(), "mem_GiB", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
repo = {"8b": "Qwen/Qwen3-8B", "4b": "Qwen/Qwen3-4B"}[sys.argv[1]]
huggingface_hub.snapshot_download(repo, revision=sys.argv[2], local_files_only=True)
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
PY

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
  echo "NOT FINISHED (exit 75): report before any resubmission; an approved resume is the same sbatch command (same EXPECT_SHA, no git pull)"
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
