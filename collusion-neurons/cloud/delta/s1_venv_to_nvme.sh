#!/bin/bash
# LOGIN NODE only, by hand, before submitting S1, after `source cloud/delta/env.sh`:  bash cloud/delta/s1_venv_to_nvme.sh
# Copies $W/venv_vllm to NVMe under the sha256 (first 16) of its freeze.txt, points the copy's scripts at the copy,
# checks it (CPU only) and only then writes READY. cloud/delta/job_s1_pilot_qwen.slurm uses a READY copy and never builds
# one. A copy that is already READY is checked again, not copied again (a job may be reading it).
set -euo pipefail
: "${W:?source cloud/delta/env.sh first}"
die() { echo "ABORT: $*" >&2; exit 1; }
SRC=$W/venv_vllm
SUM=$(sha256sum "$SRC/freeze.txt" | cut -d' ' -f1)
KEY=${SUM:0:16}
DST=${NVME_VENVS:-/work/nvme/bkfk/${USER:?}/venvs}/venv_vllm_$KEY
# a failed check must not leave the marker behind
trap 'rc=$?; [ "$rc" = 0 ] || [ ! -e "$DST/READY" ] || mv -f "$DST/READY" "$DST/READY.failed"' EXIT

if [ "$(cat "$DST/READY" 2>/dev/null)" != "$KEY" ]; then
  mkdir -p "$DST"
  rsync -a "$SRC/" "$DST/"
  # console scripts name the source interpreter in line 1: left as is, the copy's bin/vllm would run the hdd venv
  for f in "$DST"/bin/*; do
    [ -f "$f" ] && [ ! -L "$f" ] || continue
    head -n 1 "$f" | grep -aqF "#!$SRC/bin/" || continue
    sed "1s|^#!$SRC/bin/|#!$DST/bin/|" "$f" > "$f.new"
    chmod +x "$f.new"
    mv -f "$f.new" "$f"
  done
fi

[ "$(sha256sum "$DST/freeze.txt" | cut -d' ' -f1)" = "$SUM" ] || die "freeze.txt of the copy differs from the source"
[ "$(head -n 1 "$DST/bin/vllm")" = "#!$DST/bin/python" ] || die "$DST/bin/vllm does not start $DST/bin/python"
! grep -lF "$SRC" "$DST"/lib/python*/site-packages/*.pth 2>/dev/null || die "a .pth file in the copy points back to $SRC"
if command -v module >/dev/null 2>&1; then set +u; module reset; module load pytorch-conda; set -u; fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
CUDA_VISIBLE_DEVICES= "$DST/bin/python" -c '
import os, sys, vllm, torch
root = os.path.realpath(sys.argv[1]) + os.sep
assert os.path.realpath(sys.prefix) + os.sep == root, sys.prefix
for m in (vllm, torch):
    assert os.path.realpath(m.__file__).startswith(root), m.__file__
print("import ok", vllm.__version__, torch.__version__)' "$DST" || die "import test failed"
[ "$("$DST/bin/python" -m pip freeze | sha256sum | cut -d' ' -f1)" = "$SUM" ] || die "pip freeze of the copy differs"
# `vllm --version` cannot run on a GPU-less login node (vLLM 0.30 infers the device at CLI start and raises), so check
# that the CLI entry module imports from the copy instead; the shebang check above ties bin/vllm to this python.
CUDA_VISIBLE_DEVICES= "$DST/bin/python" -c 'import vllm.entrypoints.cli.main' || die "$DST/bin/vllm entry module does not import"

printf '%s\n' "$KEY" > "$DST/READY.tmp"
mv -f "$DST/READY.tmp" "$DST/READY"
echo "READY $DST"
