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
import torch, numpy, pandas, scipy
assert os.path.realpath(sys.prefix) == os.path.realpath(os.path.join(os.environ["W"], "venv_c")), sys.prefix
got = {p: version(p) for p in ("transformers", "tokenizers", "huggingface_hub", "bitsandbytes", "accelerate")}
want = dict(transformers="5.8.1", tokenizers="0.22.2", huggingface_hub="1.33.0", bitsandbytes="0.49.2", accelerate="1.16.0")
assert got == want, got
assert (torch.__version__, numpy.__version__) == ("2.8.0+cu128", "2.2.6"), (torch.__version__, numpy.__version__)
# scipy: the scorer's confirm path imports paper_c_analyze (check_frozen -> design_drops). It comes from the pytorch-conda
# base (--system-site-packages); the Mac .venv that ran the sims has 1.18.1. A mismatch stops here, before any job.
# 2026-12-22 (main, spec fix): no scipy 1.18.1 wheel exists for Delta's Python 3.11, and Delta runs NO scipy numerics: the
# jobs only score; merge and `paper_c_analyze.py design/confirm` run on the Mac (.venv, scipy 1.18.1) on the copied outputs.
# On Delta scipy only has to import (paper_c_score imports the analyzer for design_drops). Record the version; require
# the three names the analyzer imports.
from scipy.stats import rankdata, t as _t, norm as _n
assert tuple(int(x) for x in scipy.__version__.split(".")[:2]) >= (1, 11), scipy.__version__
print("venv_c pins ok:", got, "torch", torch.__version__, "numpy", numpy.__version__, "scipy", scipy.__version__,
      "pandas", pandas.__version__)
PY
