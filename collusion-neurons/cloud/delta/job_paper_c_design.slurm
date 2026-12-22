#!/bin/bash
#SBATCH --job-name=cn-pc-design
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=80g
#SBATCH --time=02:00:00
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons
# Paper C DESIGN block (PREREG_PAPER_C.md), code judging task: one model per job, cells R (fp32) / bf16 / nf4 on one A40.
# NOT SUBMITTED. Order: G3 -> setup_paper_c.sh -> job_paper_c_nf4_smoke.slurm passes -> this job. Needs, committed:
# data/paper_c/items_code_design.json, wordings_final_code.json (3 blind reads + gate); Soumil's yes in main chat.
#
# QUEUE WAIT (INEFFICIENCIES rule): gpuA40x4 had about 5-6k jobs pending on 2026-12-22 (as reported by main; not checked
# here): expect several hours to a day. FALLBACK, same file, same resume, 1 h interactive chunks, one queued job at a time
# (needs the same yes), as in run_p1_chunks.sh:
#   sbatch --wait --account=$ACCT --partition=gpuA40x4-interactive --time=01:00:00 --dependency=singleton \
#     --job-name=cn-pc-design-qwen --export=ALL,MODEL=qwen,MAXMIN=45,EXPECT_SHA=<sha> cloud/delta/job_paper_c_design.slurm
#
# Submit (three jobs: MODEL=qwen, llama, mistral) from $REPO after `source cloud/delta/env.sh`:
#   sbatch --account=$ACCT --job-name=cn-pc-design-qwen --dependency=singleton --export=ALL,MODEL=qwen,EXPECT_SHA=<sha> \
#     cloud/delta/job_paper_c_design.slurm
# ENVIRONMENT: $W/venv_c, built by cloud/delta/setup_paper_c.sh (login node; bitsandbytes 0.49.2, accelerate 1.16.0).
# It is separate from the P1 venv; setup.sh is not used or changed by Paper C.
# WEIGHTS: Mistral-7B-Instruct-v0.3 @ c170c708 is on Delta (main, 2026-12-22). The job still checks, per model, that the
# index and every shard are complete in $HF_HOME and refuses otherwise. Llama-3.1-8B weights on Delta: UNVERIFIED.
#
# COST (estimate, rates unmeasured): about 0.4 GPU-h per model, about 1.1 for the three, code task only (4,080 scored
# prompts per cell per model). The prereg's 1.3 counts 8,160 prompts, i.e. both judging tasks; QA freezes later.
# CAP (ruling 6): 2 h per model, summed over all attempts (wall.json in the output directory, enforced by the scorer,
# exit 76; --time is also 2 h), within Paper C's 28 GPU-h (cap raised from 20: PREREG_PAPER_C 10:20 rulings).
# CONFIRM JOBS (not written yet; QR 2026-12-22): ONE JOB PER MODEL PER JUDGING TASK (6 jobs), never both domains in one
# job (domains freeze separately, ruling 5). Planning rates (52 / 7 / 62 ms per prompt): (232 + 40 rerun) items x 288
# prompts x 0.121 s = 2.63 h + 0.3 loads/verdicts + 0.09 prefix = about 3.0 h per job, about 4.5 h at +50%, under the
# <= 6 h per confirm job of the 10:20 ruling (--cap-minutes 360). Both domains in one job would be about 6.0 h (9.1 at
# +50%). Core, 3 models x 2 domains + design block: 19.42 GPU-h (paper_c_qa.confirm_cost), 27.3 with scoring at +50%.
# KILL (LEDGER): any assert, prefix-cache != full forward (20 prompts, 0.01 LD), non-finite logit, OOM, or the cap
# -> cancel and report; no tweak-and-retry without an amendment.
# RESUME: exit 75 = --max-minutes reached. REPORT FIRST; then the same command, same EXPECT_SHA, no git pull.
# This job prints no LD value: only sha256 and row counts. After all three: `paper_c_score.py project` (projected core
# above the cap -> no confirm job), `merge`, then `paper_c_analyze.py design` (never prints a mean gamma).
# The freeze is per domain: this code design block gives code's D_R and SESOI only.
set -euo pipefail
: "${MODEL:?pass --export=ALL,MODEL=qwen|llama|mistral,...}"
: "${EXPECT_SHA:?pass EXPECT_SHA=<full commit sha>}"
: "${W:?source cloud/delta/env.sh before sbatch}" "${REPO:?}" "${HF_HOME:?}"
die() { echo "ABORT: $*"; exit 1; }
case "$MODEL" in qwen|llama|mistral) ;; *) die "MODEL=$MODEL is not qwen, llama or mistral" ;; esac
MAXMIN=${MAXMIN:-100}
unset ENV ALLOW_CPU_MODEL
cd "$REPO"
HEAD_SHA=$(git rev-parse HEAD)
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || die "code sha $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"
DIRTY=$(git status --porcelain -- src data cloud)
[ -z "$DIRTY" ] || die "uncommitted changes in src/data/cloud: $DIRTY"
echo "code sha $HEAD_SHA model $MODEL job ${SLURM_JOB_ID:?}"
ITEMS=data/paper_c/items_code_design.json
[ -f "$ITEMS" ] || die "$ITEMS missing (build on the Mac: src/paper_c_items.py, then commit)"

set +u; module reset
module load pytorch-conda; set -u
export PYTHONNOUSERSITE=1
source "$W/venv_c/bin/activate"       # Paper C's own venv (setup_paper_c.sh), not the P1 one
export HF_HUB_OFFLINE=1
python3 -B - "$MODEL" <<'PY' || die "pins, GPU or snapshot check failed"
import json, os, sys
import torch, transformers, tokenizers, numpy, huggingface_hub, bitsandbytes, accelerate
assert os.path.realpath(sys.prefix) == os.path.realpath(os.path.join(os.environ["W"], "venv_c")), sys.prefix
v = (transformers.__version__, tokenizers.__version__, numpy.__version__, huggingface_hub.__version__)
assert v == ("5.8.1", "0.22.2", "2.2.6", "1.33.0"), v
assert (bitsandbytes.__version__, accelerate.__version__) == ("0.49.2", "1.16.0"), (bitsandbytes.__version__, accelerate.__version__)
assert torch.__version__ == "2.8.0+cu128", torch.__version__
assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == "NVIDIA A40", "not an A40"
sys.path.insert(0, "src")
import paper_c_lib as C
m = sys.argv[1]
paths = C.check_snapshot(m)                 # index + all shards, complete; raises otherwise
tok = C.load_tokenizer(m)                   # template sha and answer ids
C.use_final(C.ROOT, "code", {m: tok})       # committed wording gate
smoke = json.load(open(f"results/cloud/paper_c/nf4_smoke/smoke_{m}_nf4.json"))
assert smoke["ok"] and smoke["scorer_sha256"] == C.sha_file("src/paper_c_score.py") and smoke["revision"] == C.PINS[m]["rev"] \
    and smoke["bitsandbytes"] == bitsandbytes.__version__, "no passing NF4 smoke of this scorer for this model"
print("pins ok; bitsandbytes", bitsandbytes.__version__, "accelerate", accelerate.__version__)
print("snapshot ok", m, C.PINS[m]["rev"], sum(p.endswith(".safetensors") for p in paths), "shards")
PY

OUT=results/cloud/paper_c/design/code/$MODEL
rc=0
srun python3 -u -B src/paper_c_score.py run --model "$MODEL" --items "$ITEMS" --block design --out "$OUT" \
  --max-minutes "$MAXMIN" --cap-minutes 120 || rc=$?
if [ "$rc" -eq 75 ]; then
  echo "NOT FINISHED (exit 75): report before any resubmission (same EXPECT_SHA, no git pull)"
  exit 75
fi
[ "$rc" -ne 76 ] || die "per-model cap of 2 h reached: report"
[ "$rc" -eq 0 ] || die "scorer exit $rc (parts kept; do not retry without reading the error)"
for c in R bf16 nf4; do
  [ -f "$OUT/meta_$c.json" ] || die "cell $c missing"
  sha256sum "$OUT/scores_$c.csv"
  echo "rows $c $(($(wc -l < "$OUT/scores_$c.csv") - 1))"
done
