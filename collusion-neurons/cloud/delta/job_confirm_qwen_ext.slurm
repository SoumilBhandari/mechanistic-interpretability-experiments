#!/bin/bash
#SBATCH --job-name=cq_confirm
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=60g
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/repo_cq/collusion-neurons
# Qwen3-8B CONFIRM, Amendment 1 of PREREG_B8_CONFIRM_QWEN.md (src/confirm_qwen_ext.py): repeat check, +3 calibration,
# pick over six rungs and, only at +2, the old CONFIRM and rung-0 anchor. Resumable, fp32, batch 1, one A40. Submit with
# cloud/delta/cq_ext_submit.sh ONLY (it enforces the 4.0 charged GPU-h cap over all cq_ jobs and sets --time from the
# remaining budget; the #SBATCH --time above is a placeholder).
# Charge (gpuA40x4: GRES/gpu=500, CPU=31.25 x 8, Mem=8 x 60, MAX_TRES): 0.5 charged GPU-h per wall hour.
# Variables: EXPECT_SHA=<sha>  CQ_SPENT_GPUH=<charged so far, from cq_ext_submit.sh>
# Exit: 0 done; 75 planned stop (submit again to resume); 3 projection above 3.4 (after +3 or CONFIRM wording 1), or the 4.0 cap; 4 edge pick (-2 or +3,
# NOT READ); 5 calibration repeat or end repeat.
# Ledger: the LEDGER line at exit; the billed figure is sacct's (scripts/ledger_sync.py, job name cq_confirm).
# Prints no LD and no P.
set -euo pipefail
: "${EXPECT_SHA:?pass EXPECT_SHA=<full commit sha>}" "${CQ_SPENT_GPUH:?pass CQ_SPENT_GPUH (use cq_ext_submit.sh)}"
: "${W:?source cloud/delta/env.sh before sbatch}" "${REPO:?}" "${HF_HOME:?}"
export CN_JOB_T0=$(date +%s)
die() { echo "ABORT: $*"; exit 1; }
phase() { echo "PHASE $(date '+%F %T') t=${SECONDS}s $*"; }
phase job start
# one ledger line however the job ends
ledger() { echo "LEDGER job=${SLURM_JOB_ID:-?} study=confirm_qwen gpus=${SLURM_GPUS_ON_NODE:-?} elapsed_s=$SECONDS spent_before_gpuh=$CQ_SPENT_GPUH rc=$1"; }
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
echo "code sha $HEAD_SHA job $SLURM_JOB_ID node $(hostname) limit $TL spent $CQ_SPENT_GPUH"

set +u; module reset
module load pytorch-conda; set -u
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$W/venv/bin/activate"
phase modules loaded
python3 -B - <<'PY' || die "version, GPU, pin or snapshot check failed"
import sys
sys.path.insert(0, "src")
import torch, transformers, tokenizers, numpy, huggingface_hub, pandas, scipy
v = (transformers.__version__, tokenizers.__version__, numpy.__version__, huggingface_hub.__version__)
assert v == ("5.8.1", "0.22.2", "2.2.6", "1.33.0"), v
assert torch.__version__ == "2.8.0+cu128", torch.__version__
import confirm_qwen_ext as E
X = E.X
assert X.code_sha() == E.BASE_CODE_SHA, "old code differs from the job that wrote the calibration parts"
E.check_blind_read()
assert torch.cuda.device_count() == 1 and "A40" in torch.cuda.get_device_name(0), "one A40"
X.L.assert_snapshot("qwen")
X.load_wordings()
print("versions", v, torch.__version__, "pandas", pandas.__version__, "scipy", scipy.__version__)
PY
phase checks passed

rc=0
srun python3 -u -B src/confirm_qwen_ext.py run --max-minutes "$MAXMIN" || rc=$?
phase "python run end rc=$rc"
case $rc in
  0) ;;
  75) echo "NOT FINISHED (exit 75): planned stop at a part boundary; submit again to resume"; exit 75 ;;
  3) echo "STOP (exit 3): projected above 3.4 charged GPU-h after +3 wording 1 (labelled calib wording 1) or CONFIRM wording 1, or past the 4.0 cap; report"; exit 3 ;;
  4) echo "STOP (exit 4): the pick over six rungs is an edge; NOT READ, report to the advisor"; exit 4 ;;
  *) echo "STOP (exit $rc): parts kept; do not retry without reading the error"; exit "$rc" ;;
esac
# the grid is complete: the PREREG reading, CPU, written to results/cloud/confirm_qwen/analysis.json (nothing printed)
srun python3 -u -B src/confirm_qwen_ext.py analyze || die "analyze failed; the scores are complete, rerun confirm_qwen_ext.py analyze on CPU"
phase done
