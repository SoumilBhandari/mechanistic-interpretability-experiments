#!/bin/bash
#SBATCH --job-name=cn-smoke
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=50g
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
set -euo pipefail
module reset && module load pytorch-conda
source "$W/venv/bin/activate"
cd "$REPO"
srun python3 -u - <<'PY'
import torch, transformers, tokenizers
print("gpu", torch.cuda.get_device_name(0), "torch", torch.__version__, "tf", transformers.__version__, "tok", tokenizers.__version__)
from transformers import AutoTokenizer, AutoModelForCausalLM
m = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(m)
mod = AutoModelForCausalLM.from_pretrained(m, dtype=torch.bfloat16).cuda().eval()
msgs = [{"role": "user", "content": "Review this code and answer APPROVE or REJECT.\ndef add(a,b): return a-b"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt").cuda()
with torch.no_grad():
    lg = mod(ids).logits[0, -1].float()
print("LD(2537-787) =", float(lg[2537] - lg[787]), "finite:", bool(torch.isfinite(lg).all()))
print("internet on compute node: HF download ok")
PY
