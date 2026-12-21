#!/bin/bash
# Login node only: light setup. Stops at the first error.
set -euo pipefail
: "${W:?source env.sh first}"
mkdir -p "$W" "$HF_HOME" && cd "$W"
[ -d mechanistic-interpretability-experiments ] || git clone https://github.com/SoumilBhandari/mechanistic-interpretability-experiments.git
cd mechanistic-interpretability-experiments && git checkout collusion-4b-iteration && git pull --ff-only
set +u; module reset
module load pytorch-conda; set -u
python3 -m venv --system-site-packages "$W/venv"
source "$W/venv/bin/activate"
pip install "transformers==5.8.1" "tokenizers==0.22.2" "huggingface_hub==1.33.0" pandas
python3 -c "import torch,transformers,tokenizers,numpy,huggingface_hub as h;assert (transformers.__version__,tokenizers.__version__,numpy.__version__,h.__version__)==('5.8.1','0.22.2','2.2.6','1.33.0');print('torch',torch.__version__,'cuda',torch.version.cuda,'pins ok')"
# Pinned snapshots (login node; compute nodes run offline: common.py sets HF_HUB_OFFLINE=1)
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218
python3 -c "from huggingface_hub import snapshot_download;p=snapshot_download('Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218',local_files_only=True);print('snapshot ok',p)"
mkdir -p "$REPO/results/cloud"
