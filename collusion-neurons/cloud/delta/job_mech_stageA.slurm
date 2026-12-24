#!/bin/bash
#SBATCH --job-name=mech_stageA
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=60g
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/repo_mech/collusion-neurons
# Mechanism stage A (DESIGN_MECH_RUNGUP.md, MECH_STAGEA_SPEC.md, src/mech_stageA.py): fp32, batch 1, one A40, Qwen3-8B
# then Llama-3.1-8B, resumable per wording. Submit with cloud/delta/mech_submit.sh ONLY (it enforces the 4.3 charged
# GPU-h cap and sets --time from the remaining budget; the #SBATCH --time above is a placeholder).
# Charge (gpuA40x4: GRES/gpu=500, CPU=31.25 x 8, Mem=8 x 60, MAX_TRES): 0.5 charged GPU-h per wall hour.
# Variables: EXPECT_SHA=<sha>  MECH_SPENT_GPUH=<charged so far, from mech_submit.sh>
# Exit: 0 done; 75 planned stop (submit again to resume); 3 cost gate (projection above 4.3); 6 no Llama site.
# Ledger: the LEDGER line at exit and results/cloud/mech_stageA/ledger_jobs.csv; the billed figure is sacct's
# (scripts/ledger_sync.py, job name mech_stageA). Prints no LD.
set -euo pipefail
: "${EXPECT_SHA:?pass EXPECT_SHA=<full commit sha>}" "${MECH_SPENT_GPUH:?pass MECH_SPENT_GPUH (use mech_submit.sh)}"
: "${W:?source cloud/delta/env.sh before sbatch}" "${REPO:?}" "${HF_HOME:?}"
export CN_JOB_T0=$(date +%s)
die() { echo "ABORT: $*"; exit 1; }
phase() { echo "PHASE $(date '+%F %T') t=${SECONDS}s $*"; }
phase job start
# one ledger record however the job ends
ledger() {
  local d=$REPO/results/cloud/mech_stageA f
  echo "LEDGER job=${SLURM_JOB_ID:-?} study=mech_stageA gpus=${SLURM_GPUS_ON_NODE:-?} elapsed_s=$SECONDS spent_before_gpuh=$MECH_SPENT_GPUH rc=$1"
  f=$d/ledger_jobs.csv
  mkdir -p "$d" || return 0
  [ -f "$f" ] || echo "job_id,sha,end,elapsed_s,charged_gpuh,spent_before_gpuh,rc" > "$f"
  echo "${SLURM_JOB_ID:-?},$EXPECT_SHA,$(date '+%FT%T'),$SECONDS,$(awk -v s="$SECONDS" 'BEGIN {printf "%.4f", s * 0.5 / 3600}'),$MECH_SPENT_GPUH,$1" >> "$f"
}
trap 'ledger $?' EXIT
TL=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %l) || die "squeue failed: cannot read the time limit"
# %l is M:SS, H:MM:SS or D-HH:MM:SS
LIMIT_MIN=$(echo "$TL" | awk -F'[-:]' '{ if (NF == 4) print $1*1440 + $2*60 + $3; else if (NF == 3) print $1*60 + $2; else if (NF == 2) print $1; else print 0 }')
[ "$LIMIT_MIN" -ge 30 ] || die "time limit '$TL' is under 30 min"
MAXMIN=$((LIMIT_MIN - 10))
unset ENV ALLOW_CPU_MODEL
[ "$(pwd -P)" = "$(cd "$REPO" && pwd -P)" ] || die "job cwd $(pwd -P) is not REPO $REPO"
cd "$REPO"
HEAD_SHA=$(git rev-parse HEAD)
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || die "code sha $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"
DIRTY=$(git status --porcelain -- src data cloud scripts)
[ -z "$DIRTY" ] || die "uncommitted changes in src/data/cloud/scripts: $DIRTY"
echo "code sha $HEAD_SHA job $SLURM_JOB_ID node $(hostname) limit $TL spent $MECH_SPENT_GPUH"

set +u; module reset
module load pytorch-conda; set -u
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
source "$W/venv/bin/activate"
phase modules loaded
python3 -B - <<'PY' || die "version, GPU, spec, pin or snapshot check failed"
import sys
sys.path.insert(0, "src")
import torch, transformers, tokenizers, numpy, huggingface_hub, pandas, scipy
v = (transformers.__version__, tokenizers.__version__, numpy.__version__, huggingface_hub.__version__)
assert v == ("5.8.1", "0.22.2", "2.2.6", "1.33.0"), v
assert torch.__version__ == "2.8.0+cu128", torch.__version__
import mech_stageA as X
assert torch.cuda.device_count() == 1 and "A40" in torch.cuda.get_device_name(0), "one A40"
X.check_spec()
X.D.check_wordings()
for m in X.MODELS:
    X.L.assert_snapshot(m)
print("versions", v, torch.__version__, "pandas", pandas.__version__, "scipy", scipy.__version__)
PY
phase checks passed

rc=0
srun python3 -u -B src/mech_stageA.py run --max-minutes "$MAXMIN" || rc=$?
phase "python run end rc=$rc"
case $rc in
  0) phase done ;;
  75) echo "NOT FINISHED (exit 75): planned stop at a unit boundary; submit again to resume"; exit 75 ;;
  3) echo "STOP (exit 3): projected above 4.3 charged GPU-h; results/cloud/mech_stageA/STOP_PROJECTION.json; report"; exit 3 ;;
  6) echo "STOP (exit 6): no Llama site (dev gap not above 0); Qwen's units are kept; report"; exit 6 ;;
  *) echo "STOP (exit $rc): parts kept; do not retry without reading the error"; exit "$rc" ;;
esac
