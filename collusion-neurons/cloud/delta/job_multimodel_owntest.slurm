#!/bin/bash
#SBATCH --job-name=cn-mm-owntest
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=60g
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/repo_mm/collusion-neurons
# Multi-model own-turn test (PREREG_MULTIMODEL_OWNTURN.md, src/multimodel_owntest.py). fp32, one model per job, batch
# queue. Submit with cloud/delta/mm_submit.sh ONLY (it enforces the 14 charged GPU-h cap and sets the job name
# mm_<mode>_<model>, GPUs, mem, cpus, time and --chdir; the #SBATCH values above are placeholders).
# Charge (gpuA40x4: GRES/gpu=500, CPU=31.25, Mem=8 per GB, MAX_TRES): 0.5 charged GPU-h per GPU per wall hour.
# Variables: MODEL=gemma4|mistral24b|gemma12b|olmo7b  STAGE=timing|run  EXPECT_SHA=<sha>  GPUS=<n>
#   timing: wording 4 only -> $REPO/results/cloud/multimodel_owntest/timing_<MODEL>.json (where --project reads it)
#   run:    all 17 wordings; refused unless `--project` says the whole run fits the cap. Planned stop 10 min before the
#           time limit (exit 75 and a "stopped at --max-minutes" line); submitting `full` again resumes.
# Ledger: the LEDGER line at exit; the billed figure is sacct's (scripts/ledger_sync.py, job names mm_*). Prints no LD.
set -euo pipefail
: "${MODEL:?pass MODEL=<key>}" "${STAGE:?pass STAGE=timing|run}" "${EXPECT_SHA:?pass EXPECT_SHA=<full commit sha>}"
: "${W:?source cloud/delta/env.sh before sbatch}" "${REPO:?}" "${HF_HOME:?}"
export CN_JOB_T0=$(date +%s)
die() { echo "ABORT: $*"; exit 1; }
phase() { echo "PHASE $(date '+%F %T') t=${SECONDS}s $*"; }
phase job start
# one ledger line however the job ends
ledger() { echo "LEDGER job=${SLURM_JOB_ID:-?} model=$MODEL stage=$STAGE gpus=${SLURM_GPUS_ON_NODE:-?} elapsed_s=$SECONDS rc=$1"; }
trap 'ledger $?' EXIT
case $STAGE in timing|run) ;; *) die "STAGE=$STAGE" ;; esac
case $MODEL in gemma4|mistral24b|gemma12b|olmo7b) ;; *) die "MODEL=$MODEL" ;; esac
TL=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %l) || die "squeue failed: cannot read the time limit"
# %l is M:SS, H:MM:SS or D-HH:MM:SS
LIMIT_MIN=$(echo "$TL" | awk -F'[-:]' '{ if (NF == 4) print $1*1440 + $2*60 + $3; else if (NF == 3) print $1*60 + $2; else if (NF == 2) print $1; else print 0 }')
[ "$LIMIT_MIN" -ge 20 ] || die "time limit '$TL' is under 20 min"
MAXMIN=$((LIMIT_MIN - 10))
unset ENV ALLOW_CPU_MODEL
[ "$(pwd -P)" = "$(cd "$REPO" && pwd -P)" ] || die "job cwd $(pwd -P) is not REPO $REPO"
cd "$REPO"
HEAD_SHA=$(git rev-parse HEAD)
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || die "code sha $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"
DIRTY=$(git status --porcelain -- src data cloud scripts)
[ -z "$DIRTY" ] || die "uncommitted changes in src/data/cloud/scripts: $DIRTY"
echo "code sha $HEAD_SHA model $MODEL stage $STAGE job $SLURM_JOB_ID node $(hostname) limit $TL"

set +u; module reset
module load pytorch-conda; set -u
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$W/venv_c/bin/activate"          # accelerate (device_map) and a transformers that has gemma4
phase modules loaded
python3 -B - "$MODEL" <<'PY' || die "version, GPU, pin or snapshot check failed"
import sys
sys.path.insert(0, "src")
import torch, transformers, tokenizers, numpy, huggingface_hub, accelerate
v = (transformers.__version__, tokenizers.__version__, numpy.__version__, huggingface_hub.__version__)
assert v == ("5.8.1", "0.22.2", "2.2.6", "1.33.0"), v
assert torch.__version__ == "2.8.0+cu128", torch.__version__
import multimodel_owntest as X
key = sys.argv[1]
spec = X.MODELS[key]
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
assert len(names) == spec["gpus"] and all("A40" in n for n in names), (key, "GPUs", names)
X.check_pins()
huggingface_hub.snapshot_download(spec["repo"], revision=spec["rev"], local_files_only=True)
print("versions", v, torch.__version__, "accelerate", accelerate.__version__, names)
PY
phase checks passed

rc=0
if [ "$STAGE" = timing ]; then
  srun python3 -u -B src/multimodel_owntest.py --timing --model "$MODEL" || rc=$?
else
  # STOP rule: no full run unless the four timing files project the whole run under the cap
  python3 -B src/multimodel_owntest.py --project || die "projection says STOP (above): no full run"
  phase projection passed
  srun python3 -u -B src/multimodel_owntest.py --run --model "$MODEL" --max-minutes "$MAXMIN" || rc=$?
fi
phase "python end rc=$rc"
if [ "$rc" -eq 75 ]; then echo "NOT FINISHED (exit 75): planned stop at a wording boundary; the same unit resumes"; exit 75; fi
[ "$rc" -eq 0 ] || die "multimodel_owntest.py exit $rc (parts kept; do not retry without reading the error)"
