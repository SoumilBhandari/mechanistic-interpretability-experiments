#!/bin/bash
# vLLM serving environment (S1 pilot and later game variants), SEPARATE from $W/venv (setup.sh) and $W/venv_c
# (setup_paper_c.sh). LOGIN NODE only, after `source cloud/delta/env.sh`:  bash cloud/delta/setup_vllm.sh
# Creates $W/venv_vllm and, if missing, clones SALT-NLP/agent-collusion (MIT) to $W/agent-collusion at the audited sha.
# Downloads Python wheels and that clone. Downloads NO model weights: the pinned snapshot must already be in $HF_HOME.
#
# Pins checked at G3 (QR, 2026-12-22): `uv pip compile` of these three pins plus $A/requirements.txt for linux x86_64
# cp311 (Delta's pytorch-conda Python 3.11.13), same two extra indexes, resolves (vllm 0.30.0+cu129, torch 2.13.0+cu129,
# torchvision 0.28.0+cu129, torchaudio 2.11.0+cu129, transformers 5.10.4, huggingface-hub 1.33.0, litellm 1.94.1,
# openai 2.52.0). transformers 5.10.4 is the lower bound vllm 0.30.0 declares. Delta's GPU driver is 595.112.13
# (results/cloud/cn-p1-8b-25601892.out; /usr/lib64/libcuda.so.595.112.13), new enough for cu129 without compat mode.
set -euo pipefail
: "${W:?source cloud/delta/env.sh first}" "${HF_HOME:?}" "${REPO:?}"
VLLM_VERSION=0.30.0
CUDA_VARIANT=cu129
TORCH_VERSION=2.13.0
TRANSFORMERS_VERSION=5.10.4     # the lower bound vllm 0.30.0 declares
AGENT_SHA=5afb2c595aa3eff6b9b829a032f4f117b36ee54d
MODEL=Qwen/Qwen3.6-27B
REV=1cda14dd71a3f47115850eb790f416f165da1cb5
V=$W/venv_vllm
A=$W/agent-collusion
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

if [ ! -d "$A/.git" ]; then
  git clone https://github.com/SALT-NLP/agent-collusion.git "$A"
  git -C "$A" checkout --detach "$AGENT_SHA"
fi
[ "$(git -C "$A" rev-parse HEAD)" = "$AGENT_SHA" ] || { echo "ABORT: $A is not at $AGENT_SHA"; exit 1; }
[ -z "$(git -C "$A" status --porcelain)" ] || { echo "ABORT: $A has local changes"; exit 1; }

set +u; module reset
module load pytorch-conda; set -u
[ -d "$V" ] || python3 -m venv "$V"                 # no --system-site-packages: vLLM brings its own torch
# one resolve, so a conflict between vLLM and the repo's pins fails here
"$V/bin/python" -m pip install --no-cache-dir \
  "vllm==$VLLM_VERSION+$CUDA_VARIANT" "torch==$TORCH_VERSION+$CUDA_VARIANT" "transformers==$TRANSFORMERS_VERSION" \
  -r "$A/requirements.txt" \
  --extra-index-url "https://wheels.vllm.ai/$VLLM_VERSION/$CUDA_VARIANT/" \
  --extra-index-url "https://download.pytorch.org/whl/$CUDA_VARIANT"
"$V/bin/python" -m pip check
"$V/bin/python" -m pip freeze > "$V/freeze.txt"

LITELLM_MODE=PRODUCTION LITELLM_LOCAL_MODEL_COST_MAP=True HF_HUB_OFFLINE=1 "$V/bin/python" - "$V" "$MODEL" "$REV" <<'PY'
import json, os, sys
from importlib.metadata import version
venv, model, rev = sys.argv[1:4]
assert os.path.realpath(sys.prefix) == os.path.realpath(venv), sys.prefix
want = {"vllm": "0.30.0+cu129", "torch": "2.13.0+cu129", "transformers": "5.10.4", "litellm": "1.94.1",
        "openai": "2.52.0", "boto3": "1.43.62", "pytest": "9.1.1", "python-dotenv": "1.2.2"}
got = {p: version(p) for p in want}
assert got == want, got
import torch, litellm, huggingface_hub
assert torch.version.cuda == "12.9", torch.version.cuda
snap = huggingface_hub.snapshot_download(model, revision=rev, local_files_only=True)
shards = set(json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"].values())
missing = sorted(s for s in shards if not os.path.exists(os.path.join(snap, s)))
assert shards and not missing, f"snapshot incomplete: {missing[:3]} ({len(missing)} of {len(shards)} shards)"
print("versions", got)
print("snapshot", snap, len(shards), "shards")
PY
"$V/bin/python" "$REPO/scripts/s1_pilot_sequences.py" check --agent-repo "$A" --seqs "$REPO/data/s1_pilot/sequences"
sha256sum "$V/freeze.txt"
echo "venv_vllm ready"
