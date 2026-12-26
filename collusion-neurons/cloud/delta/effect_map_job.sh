# Body of job_effect_map_a40.slurm and job_effect_map_a100.slurm (sourced, never submitted by hand). DESIGN_EFFECT_MAP.md, src/effect_map.py.
# Variables (export_vars of a stream unit): MODEL=<registry key>  STAGE=run|gen|check  EXPECT_SHA=<full commit sha>
#   run:  NATURAL=<items file>|none (default $EM/items/<base>.json; made on the Mac by `items`,
#         then scripts/effect_map_unreserved.py items). Refused if it holds a task reserved for Paper C (advisor, 2026-12-25).
#   gen:  temperature = gen_temperature in data/effect_map/pins.json; reserved tasks left out; finished generations of the
#         earlier runs over all tasks (results/cloud/effect_map/gen/parts_$MODEL) are reused, without the reserved ones
#   MAXMIN (default 45): planned stop at a block boundary, exit 75 and a "stopped at --max-minutes" line.
#   VENV (default $W/venv; multi-GPU needs accelerate, e.g. VENV=$W/venv_c).
#   run units pass --pad-gate $EM/pad_gate_${SLURM_JOB_PARTITION}_$MODEL.json (rule (a) on CUDA, one
#   gate per partition and model; src/effect_map.py read_gate). No partition in the environment = ABORT.
# Needs GPU_WANT from the header file (substring of the GPU name). Prints no verdict value.
: "${MODEL:?pass MODEL=<key>}" "${STAGE:?pass STAGE=run|gen|check}" "${GPU_WANT:?}"
: "${EXPECT_SHA:?pass EXPECT_SHA=<full commit sha>}"
: "${W:?source cloud/delta/env.sh before sbatch}" "${REPO:?}" "${HF_HOME:?}"
die() { echo "ABORT: $*"; exit 1; }
case "$STAGE" in run|gen|check) ;; *) die "STAGE=$STAGE" ;; esac
MAXMIN=${MAXMIN:-45}
EM=results/cloud/effect_map_unreserved                     # outputs without the tasks reserved for Paper C
VENV=${VENV:-$W/venv}
PART=${SLURM_JOB_PARTITION:-}
[[ $PART =~ ^[A-Za-z0-9_-]+$ ]] || die "SLURM_JOB_PARTITION unknown ('$PART'): the pad gate is per partition and model"
TL=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %l) || die "squeue failed: cannot verify the time limit"
[ "$TL" = "1:00:00" ] || die "time limit is $TL, must be 1:00:00"
unset ENV ALLOW_CPU_MODEL
cd "$REPO"
HEAD_SHA=$(git rev-parse HEAD)
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || die "code sha $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"
DIRTY=$(git status --porcelain -- src data cloud)
[ -z "$DIRTY" ] || die "uncommitted changes in src/data/cloud: $DIRTY"
echo "code sha $HEAD_SHA model $MODEL stage $STAGE job $SLURM_JOB_ID"

set +u; module reset
module load pytorch-conda; set -u
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
source "$VENV/bin/activate"
BASE=$(python3 -B - "$MODEL" "$GPU_WANT" <<'PY'
import sys
sys.path.insert(0, "src")
import torch, transformers, tokenizers, numpy, huggingface_hub
v = (transformers.__version__, tokenizers.__version__, numpy.__version__, huggingface_hub.__version__)
assert v == ("5.8.1", "0.22.2", "2.2.6", "1.33.0"), v
assert torch.__version__ == "2.8.0+cu128", torch.__version__
assert torch.cuda.is_available(), "no CUDA"
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
assert all(sys.argv[2] in n for n in names), names
if len(names) > 1:
    import accelerate
import effect_map as M
key = sys.argv[1]
assert len(names) >= M.MODELS[key]["min_gpus"], (key, "needs more GPUs", names)
rev = M.revision(key)                                   # refuses an unset revision
# files no load reads; without this the completeness check (cached repo listing) refuses the pinned-file downloads
huggingface_hub.snapshot_download(M.MODELS[key]["repo"], revision=rev, local_files_only=True,
    ignore_patterns=["original/*", "metal/*", "consolidated*", "*.md", ".gitattributes", "LICENSE*", "USE_POLICY*", "USAGE_POLICY*"])
print(M.base_of(key))
PY
) || die "pins, GPU, revision or snapshot check failed"
echo "node $(hostname) base $BASE"
if [ "${FIT_CHECK:-0}" = 1 ]; then                        # set by the A100 header only (40 GB cards)
  python3 -B cloud/delta/effect_map_fit.py "$MODEL" "$STAGE" "${NATURAL:-$EM/items/$BASE.json}" \
    || die "GPU memory fit check failed (run this unit on a 48 GB A40 instead, after reporting)"
fi

rc=0
case "$STAGE" in
  check) srun python3 -u -B src/effect_map.py check --model "$MODEL" || rc=$? ;;
  gen)
    OLD=results/cloud/effect_map/gen/parts_$MODEL; reuse=()
    if [ -d "$OLD" ]; then reuse=(--reuse "$OLD"); fi
    srun python3 -u -B scripts/effect_map_unreserved.py gen --model "$MODEL" --out "$EM/gen" ${reuse[@]+"${reuse[@]}"} --max-minutes "$MAXMIN" || rc=$? ;;
  run)
    NATURAL=${NATURAL:-$EM/items/$BASE.json}
    if [ "$NATURAL" = none ]; then nat=(--no-natural)
    else [ -f "$NATURAL" ] || die "natural items $NATURAL missing (gen, then 'items' on the Mac, then copy here)"; nat=(--natural "$NATURAL")
      python3 -B scripts/effect_map_unreserved.py verify --items "$NATURAL" || die "natural items $NATURAL hold reserved tasks"; fi
    # rule (a) on CUDA: each model's first run on a partition writes its gate (rows_check before scoring); its later runs there read it
    srun python3 -u -B src/effect_map.py run --model "$MODEL" --out "$EM/$MODEL" \
      "${nat[@]}" --max-minutes "$MAXMIN" --pad-gate "$EM/pad_gate_${PART}_$MODEL.json" || rc=$? ;;
esac
if [ "$rc" -eq 75 ]; then echo "NOT FINISHED (exit 75): planned stop at a block boundary; the same unit resumes"; exit 75; fi
[ "$rc" -eq 0 ] || die "effect_map.py exit $rc (parts kept; do not retry without reading the error)"
