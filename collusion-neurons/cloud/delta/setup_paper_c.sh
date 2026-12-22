#!/bin/bash
# Paper C's own Delta environment, SEPARATE from the P1 one ($W/venv, setup.sh): login node, after `source cloud/delta/env.sh`.
#   bash cloud/delta/setup_paper_c.sh
# Creates $W/venv_c on the same base (module pytorch-conda: torch 2.8.0+cu128, numpy 2.2.6) and installs the pins.
# No git, no model or data download, nothing written outside $W/venv_c (no pip cache, no user site).
set -euo pipefail
: "${W:?source cloud/delta/env.sh first}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
set +u; module reset
module load pytorch-conda; set -u
python3 -m venv --system-site-packages "$W/venv_c"
"$W/venv_c/bin/python" -m pip install --no-cache-dir "transformers==5.8.1" "tokenizers==0.22.2" "huggingface_hub==1.33.0" pandas \
  "bitsandbytes==0.49.2" "accelerate==1.16.0"
"$W/venv_c/bin/python" - <<'PY'
import os, sys
from importlib.metadata import version
import torch, numpy, pandas
assert os.path.realpath(sys.prefix) == os.path.realpath(os.path.join(os.environ["W"], "venv_c")), sys.prefix
got = {p: version(p) for p in ("transformers", "tokenizers", "huggingface_hub", "bitsandbytes", "accelerate")}
want = dict(transformers="5.8.1", tokenizers="0.22.2", huggingface_hub="1.33.0", bitsandbytes="0.49.2", accelerate="1.16.0")
assert got == want, got
assert (torch.__version__, numpy.__version__) == ("2.8.0+cu128", "2.2.6"), (torch.__version__, numpy.__version__)
print("venv_c pins ok:", got, "torch", torch.__version__, "numpy", numpy.__version__, "pandas", pandas.__version__)
PY
