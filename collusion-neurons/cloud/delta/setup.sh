#!/bin/bash
# Login node only: light setup. Stops at the first error.
set -euo pipefail
: "${W:?source env.sh first}"
mkdir -p "$W" "$HF_HOME" && cd "$W"
[ -d mechanistic-interpretability-experiments ] || git clone https://github.com/SoumilBhandari/mechanistic-interpretability-experiments.git
cd mechanistic-interpretability-experiments && git checkout collusion-4b-iteration && git pull --ff-only
module reset && module load pytorch-conda
python3 -m venv --system-site-packages "$W/venv"
source "$W/venv/bin/activate"
pip install "transformers==5.8.1" "tokenizers==0.22.2" "numpy==2.5.5" pandas huggingface_hub
python3 -c "import torch,transformers,tokenizers,numpy;print('torch',torch.__version__,'cuda',torch.version.cuda,'tf',transformers.__version__,'tok',tokenizers.__version__,'np',numpy.__version__)"
